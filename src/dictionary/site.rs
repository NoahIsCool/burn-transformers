//! Places in a model that a dictionary reads or writes.
//!
//! An [`ActivationSite`] presents one `[batch, token, channel]` activation,
//! whatever hook points it is made of:
//!
//! | site | points | activation |
//! | --- | --- | --- |
//! | point | `p: [b, t, c]` | `p` |
//! | sum | `p_1, …, p_n: [b, t, c]`, in emission order | `Σ_i p_i` |
//! | all heads | `z: [b, h, t, c]` | the heads of a token side by side, `[b, t, h·c]` |
//! | one head | `z: [b, h, t, c]` | `z[:, i]`, `[b, t, c]` |
//!
//! Sums exist because the residual stream between a block's two sublayers has
//! no point of its own, although dictionaries are trained on it: it is the sum
//! of the block's input and its attention output. Writing `x'` to a sum changes
//! its last term, `p_n ← x' − (p_1 + … + p_{n−1})`. The model's own addition then
//! gives `x'` up to its rounding, and exactly zero for `x' = 0`: a remainder
//! would not stay small, because the next normalization scales it up. Elements
//! that `x'` leaves alone keep their `p_n` exactly.
//!
//! Some activations can only be read. A *normalized* site is a function of the
//! residual stream, not something the model stores; and a value that only one
//! sublayer reads cannot be replaced by changing the stream that every later
//! sublayer reads, too.
//!
//! # Order of actions
//!
//! A site stands at the place of its last point. Actions registered there run
//! in the order of their registration. The model has finished everything
//! before that place, so the earlier terms of a sum are read after all actions
//! at *their* points, including those registered later. Otherwise the sum
//! would mix the unedited `p_1` with a `p_n` that the model computed from the
//! edited one, a value that occurs in no run of the model.

use std::{cell::RefCell, rc::Rc};

use burn::tensor::{DType, Tensor, backend::Backend};

use crate::{
    Error, Result,
    architecture::NormalizationSpec,
    intervention::{Capture, Hooks, Layer, Point, PointInfo, Selection, Site},
    normalization::{RmsNormRootMode, scale_free_rms_norm},
};

/// One activation that a dictionary reads or writes, as `[batch, token, channel]`.
///
/// Create it from a point, with one of the constructors, or by resolving a
/// published hook name with [`BlockLayout::site`](super::BlockLayout::site).
#[derive(Clone, Debug, PartialEq)]
pub struct ActivationSite {
    /// Points and how they combine.
    form: SiteForm,
    /// Weightless normalization applied to the combined value.
    normalization: Option<Normalization>,
    /// Whether replacing the points' values replaces exactly this activation.
    writable: bool,
    /// Whether also the last point is read after all other actions there; see
    /// [`Self::upstream_of`].
    settled: bool,
}

/// How hook points combine into one activation.
#[derive(Clone, Debug, PartialEq)]
enum SiteForm {
    /// Sum of residual-width points.
    Sum(
        /// Terms in emission order; never empty.
        Vec<Point<3>>,
    ),
    /// Attention heads stored as `[batch, head, token, channel]`.
    Heads {
        /// Point with a head axis.
        point: Point<4>,
        /// The one selected head, or all heads side by side.
        head: Option<usize>,
    },
}

/// What to do with an activation that the model just computed.
pub(super) enum Change<B: Backend> {
    /// Leave it as it is.
    Keep,
    /// Use another activation instead.
    Replace(
        /// New value, `[batch, token, channel]`.
        Tensor<B, 3>,
    ),
    /// Add something to it. In a sum, this is exact where replacing the total
    /// would first round the total.
    Add(
        /// Change, `[batch, token, channel]`.
        Tensor<B, 3>,
    ),
}

/// Normalization over channels without learned parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Normalization {
    /// Whether the channel mean is subtracted first, as in LayerNorm.
    center: bool,
    /// Stabilizer `ε` below the root.
    epsilon: f64,
}

impl From<Point<3>> for ActivationSite {
    /// The activation at one point, unchanged.
    fn from(point: Point<3>) -> Self {
        Self::new(SiteForm::Sum(vec![point]))
    }
}

impl ActivationSite {
    // Construction.

    /// A writable site without normalization.
    const fn new(form: SiteForm) -> Self {
        Self {
            form,
            normalization: None,
            writable: true,
            settled: false,
        }
    }

    /// The sum of several points, which the model must emit in the given order.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for an empty list.
    pub fn sum(points: Vec<Point<3>>) -> Result<Self> {
        if points.is_empty() {
            return Err(Error::configuration(
                "dictionary.site",
                "a sum needs at least one point",
            ));
        }
        Ok(Self::new(SiteForm::Sum(points)))
    }

    /// The residual stream after a block's first sublayer: `residual_pre + attention_output`.
    ///
    /// Valid for blocks that add their attention output to the residual before
    /// the MLP reads it, when `attention_output` is what is added.
    #[must_use]
    pub fn residual_mid(layer: Layer) -> Self {
        Self::new(SiteForm::Sum(vec![
            layer.residual_pre(),
            layer.attention_output(),
        ]))
    }

    /// All heads of a `[batch, head, token, channel]` point side by side, `[batch, token, head · channel]`.
    ///
    /// Channel `h · c + i` is channel `i` of head `h`, the order of
    /// `rearrange(z, "... head channel -> ... (head channel)")`.
    #[must_use]
    pub const fn heads(point: Point<4>) -> Self {
        Self::new(SiteForm::Heads { point, head: None })
    }

    /// One head of a `[batch, head, token, channel]` point, `[batch, token, channel]`.
    #[must_use]
    pub const fn head(point: Point<4>, head: usize) -> Self {
        Self::new(SiteForm::Heads {
            point,
            head: Some(head),
        })
    }

    /// The same activation normalized over channels *without* a learned scale or bias.
    ///
    /// ```text
    /// Rms     x / √(mean(x²) + ε)
    /// Layer   (x − mean(x)) / √(mean((x − mean(x))²) + ε)
    /// ```
    ///
    /// Computed in F32, like the model's own normalization, and returned in
    /// the activation's dtype. The result is read-only.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a stabilizer that is not finite and
    /// positive.
    pub fn normalized(mut self, normalization: NormalizationSpec) -> Result<Self> {
        normalization.validate("dictionary.site.normalization")?;
        self.normalization = Some(Normalization {
            center: matches!(normalization, NormalizationSpec::Layer { .. }),
            epsilon: normalization.epsilon(),
        });
        Ok(self.read_only())
    }

    /// The same activation, refusing edits.
    ///
    /// Use it when the points carry more than this activation, so that
    /// changing them would change the model elsewhere.
    #[must_use]
    pub const fn read_only(mut self) -> Self {
        self.writable = false;
        self
    }

    /// This activation as something that is computed at `target` reads it.
    ///
    /// If `target` lies at a later place of the model, that is the value after
    /// all actions at this site. At the same place, only the actions registered
    /// before count.
    pub(super) fn upstream_of(&self, target: &Self) -> Self {
        Self {
            settled: self.points().last() != target.points().last(),
            ..self.clone().read_only()
        }
    }

    // Description.

    /// The points this activation is computed from, in emission order.
    ///
    /// Compare them with a model's `activation_points()` to see whether the
    /// site exists there.
    #[must_use]
    pub fn points(&self) -> Vec<PointInfo> {
        match &self.form {
            SiteForm::Sum(points) => points.iter().map(Point::info).collect(),
            SiteForm::Heads { point, .. } => vec![point.info()],
        }
    }

    /// Whether the activation can be replaced; see [`Self::read_only`].
    #[must_use]
    pub const fn is_writable(&self) -> bool {
        self.writable
    }

    /// Point names for messages.
    fn names(&self) -> String {
        self.points()
            .into_iter()
            .map(|point| format!("`{}`", point.name))
            .collect::<Vec<_>>()
            .join(" and ")
    }

    /// Applies the site's normalization, if any.
    fn normalize<B: Backend>(&self, activation: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        let Some(Normalization { center, epsilon }) = self.normalization else {
            return Ok(activation);
        };
        let dtype = activation.dtype();
        let mut wide = activation.cast(DType::F32);
        if center {
            wide = wide.clone() - wide.mean_dim(2);
        }
        Ok(scale_free_rms_norm(wide, epsilon, RmsNormRootMode::DivideBySqrt)?.cast(dtype))
    }

    // Reading.

    /// Retains the activation of the next run, detached from the gradient graph.
    ///
    /// Actions at a site run in registration order: a capture registered
    /// before an edit of the same site returns the original values. Whatever
    /// the model computes earlier has its final value: a capture of
    /// [`Self::residual_mid`] includes every edit of the block's input. Read
    /// the result with [`SiteCapture::get`].
    pub fn capture<B: Backend>(&self, hooks: &mut Hooks<'_, B>) -> SiteCapture {
        self.capture_impl(hooks, false, false)
    }

    /// Retains the activation of a complete text, from its first column on.
    ///
    /// A sequence that continues a filled cache cannot offer that and is
    /// refused, whereas [`Self::capture`] starts with the first column after it.
    pub(super) fn capture_from_start<B: Backend>(&self, hooks: &mut Hooks<'_, B>) -> SiteCapture {
        self.capture_impl(hooks, false, true)
    }

    /// Retains the activation of the next run together with its gradient graph.
    pub fn capture_with_grad<B: Backend>(&self, hooks: &mut Hooks<'_, B>) -> SiteCapture {
        self.capture_impl(hooks, true, false)
    }

    /// Registers one capture per point.
    ///
    /// `from_start` selects the columns from zero on explicitly.
    fn capture_impl<B: Backend>(
        &self,
        hooks: &mut Hooks<'_, B>,
        with_grad: bool,
        from_start: bool,
    ) -> SiteCapture {
        let handles = match &self.form {
            SiteForm::Sum(points) => PointCaptures::Sum(
                points
                    .iter()
                    .enumerate()
                    .map(|(index, point)| {
                        let earlier = index + 1 < points.len();
                        let selection = select(point, from_start, earlier || self.settled);
                        if with_grad {
                            hooks.capture_with_grad(selection)
                        } else {
                            hooks.capture(selection)
                        }
                    })
                    .collect(),
            ),
            SiteForm::Heads { point, head } => {
                let mut selection = select(point, from_start, self.settled);
                if let Some(head) = head {
                    selection = selection.head(*head);
                }
                PointCaptures::Heads(if with_grad {
                    hooks.capture_with_grad(selection)
                } else {
                    hooks.capture(selection)
                })
            }
        };
        SiteCapture {
            site: self.clone(),
            handles,
        }
    }

    /// Passes the activation to `read` while the model runs, without changing it.
    ///
    /// Unlike an observer, `read` receives the activation with its gradient
    /// graph and can fail. It sees the effect of the same edits as
    /// [`Self::capture`].
    pub fn try_read<'a, B: Backend>(
        &self,
        hooks: &mut Hooks<'a, B>,
        mut read: impl FnMut(Tensor<B, 3>) -> Result<()> + 'a,
    ) {
        self.try_read_at(hooks, move |activation, _| read(activation));
    }

    /// [`Self::try_read`], knowing which columns of the text the activation covers.
    ///
    /// During a generation `read` runs once per model call, with the tokens of that call.
    pub fn try_read_at<'a, B: Backend>(
        &self,
        hooks: &mut Hooks<'a, B>,
        mut read: impl FnMut(Tensor<B, 3>, &Site) -> Result<()> + 'a,
    ) {
        let form = self.clone();
        self.register(hooks, move |activation, site| {
            read(form.normalize(activation)?, site)?;
            Ok(Change::Keep)
        });
    }

    // Writing.

    /// Replaces the activation by the result of `edit` while the model runs.
    ///
    /// `edit` must return the shape, dtype, and device it received.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a read-only site. Errors of `edit`
    /// and changed shapes or dtypes are reported by the run, naming the point.
    pub fn try_edit<'a, B: Backend>(
        &self,
        hooks: &mut Hooks<'a, B>,
        mut edit: impl FnMut(Tensor<B, 3>) -> Result<Tensor<B, 3>> + 'a,
    ) -> Result<()> {
        self.try_edit_at(hooks, move |activation, _| edit(activation))
    }

    /// [`Self::try_edit`], knowing which columns of the text the activation covers.
    ///
    /// During a generation `edit` runs once per model call, with the tokens of
    /// that call. The result equals one pass over the complete text if `edit`
    /// treats each token on its own.
    ///
    /// # Errors
    ///
    /// As [`Self::try_edit`].
    pub fn try_edit_at<'a, B: Backend>(
        &self,
        hooks: &mut Hooks<'a, B>,
        mut edit: impl FnMut(Tensor<B, 3>, &Site) -> Result<Tensor<B, 3>> + 'a,
    ) -> Result<()> {
        self.try_change(hooks, move |activation, site| {
            edit(activation, site).map(Change::Replace)
        })
    }

    /// Changes the activation as `change` decides.
    ///
    /// # Errors
    ///
    /// As [`Self::try_edit`].
    pub(super) fn try_change<'a, B: Backend>(
        &self,
        hooks: &mut Hooks<'a, B>,
        change: impl FnMut(Tensor<B, 3>, &Site) -> Result<Change<B>> + 'a,
    ) -> Result<()> {
        self.require_writable()?;
        self.register(hooks, change);
        Ok(())
    }

    /// Refuses edits of a read-only site, before anything is registered.
    pub(super) fn require_writable(&self) -> Result<()> {
        if self.is_writable() {
            return Ok(());
        }
        Err(Error::configuration(
            "dictionary.site",
            format!(
                "the activation read from {} cannot be replaced there without changing the model elsewhere",
                self.names()
            ),
        ))
    }

    /// Registers `step` on the combined, not yet normalized activation.
    fn register<'a, B: Backend>(
        &self,
        hooks: &mut Hooks<'a, B>,
        step: impl FnMut(Tensor<B, 3>, &Site) -> Result<Change<B>> + 'a,
    ) {
        let settled = self.settled;
        match &self.form {
            SiteForm::Sum(points) => register_sum(points, settled, hooks, step),
            SiteForm::Heads { point, head } => register_heads(point, *head, settled, hooks, step),
        }
    }
}

/// Selects a complete point.
///
/// `from_start` names its columns from zero on explicitly, and `settled` runs
/// the action after all others at the point.
fn select<const D: usize>(point: &Point<D>, from_start: bool, settled: bool) -> Selection<D> {
    let selection = if from_start {
        point.tokens(0..)
    } else {
        Selection::from(point)
    };
    if settled {
        selection.settled()
    } else {
        selection
    }
}

/// Registers `step` on a sum: earlier points accumulate, the last one runs it.
///
/// The partial sum lives in a cell shared by the points' callbacks. The first
/// point always overwrites it, so a failed run leaves nothing for the next.
/// Earlier points are always read after all other actions there, and the last
/// one if it is `settled`.
fn register_sum<'a, B: Backend>(
    points: &[Point<3>],
    settled: bool,
    hooks: &mut Hooks<'a, B>,
    mut step: impl FnMut(Tensor<B, 3>, &Site) -> Result<Change<B>> + 'a,
) {
    let Some((last, earlier)) = points.split_last() else {
        return;
    };
    let partial = Rc::new(RefCell::new(None::<Tensor<B, 3>>));
    for (index, point) in earlier.iter().enumerate() {
        let partial = Rc::clone(&partial);
        hooks.try_edit(select(point, false, true), move |value: Tensor<B, 3>| {
            let sum = if index == 0 {
                value.clone()
            } else {
                partial.borrow_mut().take().ok_or_else(out_of_order)? + value.clone()
            };
            *partial.borrow_mut() = Some(sum);
            Ok(value)
        });
    }
    let single = earlier.is_empty();
    let last = select(last, false, settled);
    hooks.try_edit_at(last, move |value: Tensor<B, 3>, site| {
        let before = if single {
            None
        } else {
            Some(partial.borrow_mut().take().ok_or_else(out_of_order)?)
        };
        let total = match &before {
            Some(before) => before.clone() + value.clone(),
            None => value.clone(),
        };
        Ok(match step(total.clone(), site)? {
            Change::Keep => value,
            Change::Add(change) => {
                check_same_form(&value, &change)?;
                value + change
            }
            Change::Replace(replacement) => {
                check_same_form(&value, &replacement)?;
                match before {
                    Some(before) => last_term(before, value, total, replacement),
                    None => replacement,
                }
            }
        })
    });
}

/// The last term that turns the sum `before + value = total` into `replacement`.
///
/// | element | new last term | rounding |
/// | --- | --- | --- |
/// | changed | `replacement − before` | once; none for a replacement of zero |
/// | equal to the total | `value + (replacement − total)` | none, so it is `value` |
///
/// The subtraction in the first row need not give `value` back where the
/// replacement changes nothing, hence the second row. Its difference is zero,
/// but it carries the gradient: in both rows the derivative with respect to
/// the replacement is one, so an edit that starts out neutral can be learned.
fn last_term<B: Backend>(
    before: Tensor<B, 3>,
    value: Tensor<B, 3>,
    total: Tensor<B, 3>,
    replacement: Tensor<B, 3>,
) -> Tensor<B, 3> {
    let unchanged = replacement.clone().equal(total.clone());
    let kept = value + (replacement.clone() - total);
    (replacement - before).mask_where(unchanged, kept)
}

/// Checks that a new or added activation has the shape and dtype of the original.
///
/// Tensor arithmetic would otherwise broadcast an extent of one or panic.
fn check_same_form<B: Backend>(original: &Tensor<B, 3>, change: &Tensor<B, 3>) -> Result<()> {
    if original.dims() != change.dims() || original.dtype() != change.dtype() {
        return Err(Error::shape(
            "dictionary.site",
            format!("{:?} {:?}", original.dims(), original.dtype()),
            format!("{:?} {:?}", change.dims(), change.dtype()),
        ));
    }
    Ok(())
}

/// Error for a sum whose points were emitted in another order than declared.
fn out_of_order() -> Error {
    Error::configuration(
        "dictionary.site",
        "the points of a summed activation were not emitted in the declared order",
    )
}

/// Registers `step` on one or all heads of a `[batch, head, token, channel]` point.
///
/// If `settled`, it runs after all other actions there.
fn register_heads<'a, B: Backend>(
    point: &Point<4>,
    head: Option<usize>,
    settled: bool,
    hooks: &mut Hooks<'a, B>,
    mut step: impl FnMut(Tensor<B, 3>, &Site) -> Result<Change<B>> + 'a,
) {
    let edit = move |heads: Tensor<B, 4>, site: &Site| {
        let shape = heads.dims();
        let joined = join_heads(heads.clone());
        Ok(match step(joined.clone(), site)? {
            Change::Keep => heads,
            Change::Add(change) => {
                check_same_form(&joined, &change)?;
                heads + split_heads(change, shape)
            }
            Change::Replace(replacement) => {
                check_same_form(&joined, &replacement)?;
                split_heads(replacement, shape)
            }
        })
    };
    let selection = select(point, false, settled);
    match head {
        Some(head) => hooks.try_edit_at(selection.head(head), edit),
        None => hooks.try_edit_at(selection, edit),
    }
}

/// `[batch, head, token, channel]` to `[batch, token, head · channel]`.
fn join_heads<B: Backend>(heads: Tensor<B, 4>) -> Tensor<B, 3> {
    let [batch, count, tokens, channels] = heads.dims();
    if count == 1 {
        return heads.reshape([batch, tokens, channels]);
    }
    heads
        .swap_dims(1, 2)
        .reshape([batch, tokens, count * channels])
}

/// Inverse of [`join_heads`] for the original `[batch, head, token, channel]` shape.
fn split_heads<B: Backend>(
    joined: Tensor<B, 3>,
    [batch, count, tokens, channels]: [usize; 4],
) -> Tensor<B, 4> {
    joined
        .reshape([batch, tokens, count, channels])
        .swap_dims(1, 2)
}

/// Handle to a site's activation, retained by [`ActivationSite::capture`].
#[derive(Clone, Debug)]
pub struct SiteCapture {
    /// Site whose points were captured.
    site: ActivationSite,
    /// One handle per point.
    handles: PointCaptures,
}

/// Capture handles in the form of the site they belong to.
#[derive(Clone, Debug)]
enum PointCaptures {
    /// Terms of a sum.
    Sum(
        /// One handle per term, in emission order.
        Vec<Capture<3>>,
    ),
    /// All heads, or one selected head.
    Heads(
        /// Handle of the point with a head axis.
        Capture<4>,
    ),
}

impl SiteCapture {
    /// The activation of the last successful run, `[batch, token, channel]`.
    ///
    /// # Errors
    ///
    /// Returns a configuration error before a successful run or for another
    /// [`Hooks`] collection.
    pub fn get<B: Backend>(&self, hooks: &Hooks<'_, B>) -> Result<Tensor<B, 3>> {
        let combined = match &self.handles {
            PointCaptures::Sum(handles) => {
                let mut sum = None::<Tensor<B, 3>>;
                for handle in handles {
                    let value = hooks.get(handle)?;
                    sum = Some(match sum {
                        Some(sum) => sum + value,
                        None => value,
                    });
                }
                sum.ok_or_else(|| {
                    Error::configuration("dictionary.site", "a sum needs at least one point")
                })?
            }
            PointCaptures::Heads(handle) => join_heads(hooks.get(handle)?),
        };
        self.site.normalize(combined)
    }
}

#[cfg(test)]
#[path = "site_tests.rs"]
mod tests;
