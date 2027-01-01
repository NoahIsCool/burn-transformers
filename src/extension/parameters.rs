//! The parameters of added layers: drawn once, owned by one layer, loaded together.
//!
//! # Why a layer needs parameters of its own
//!
//! A layer often starts as a copy of a part of the model: a transcoder begins with
//! the weights of the MLP it replaces. Burn recognizes a weight by two marks, which a
//! copy shares: its identifier ([`ParamId`]) and its node in the gradient graph. After
//! the backward pass Burn visits the module, and the first parameter with a node takes
//! the node's gradient, under its own identifier. Then the optimizer visits the module,
//! and the first parameter with that identifier takes the update. Both times the model
//! comes before the layers that were added to it:
//!
//! ```text
//! model.mlp.weight    id 7    takes the update, even when it is frozen
//! layer.weight        id 7    finds nothing left and never changes
//! ```
//!
//! The frozen model would change and the layer would not learn. [`OwnParameters`]
//! therefore gives a layer that joins a model an identifier and a node of its own
//! for every parameter that something else owns already.
//!
//! # Why they are drawn at once
//!
//! Burn draws a random parameter when something first reads it, and a copy made
//! before that draws other values. Added layers are copied for every pass and to be
//! saved, so their parameters get their values when the layer joins the model.

use std::collections::{HashMap, HashSet};

use burn::{
    module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId, list_param_ids},
    tensor::{Bool, DType, Int, Tensor, backend::Backend},
};

// Identity.

/// Separates the parameters of joining layers from those that exist already.
#[derive(Debug, Default)]
pub(super) struct OwnParameters {
    /// Identifiers of the model and of the layers that joined before.
    taken: HashSet<ParamId>,
    /// New identifiers of the joining layer, by the ones it came with.
    renamed: HashMap<ParamId, ParamId>,
}

impl OwnParameters {
    /// Reserves the parameters of `model` without drawing pending ones.
    pub(super) fn beside<B: Backend>(model: &impl Module<B>) -> Self {
        let mut own = Self::default();
        model.visit(&mut own);
        own
    }

    /// Makes every parameter of `layer` its own and reserves them.
    ///
    /// A parameter that nothing else owns keeps its identifier, so that the state of
    /// an optimizer still finds it. Two fields of the layer with one identifier keep
    /// sharing one, which
    /// [`validate_trainable_module`](crate::training::validate_trainable_module)
    /// reports before training.
    pub(super) fn claim<B: Backend, L: Module<B>>(&mut self, layer: L) -> L {
        self.renamed.clear();
        let layer = layer.map(self);
        layer.visit(self);
        layer
    }

    /// Makes the parameters of `layer` its own if it shares one of them.
    ///
    /// Unlike [`Self::claim`], this leaves a layer without a shared parameter exactly as
    /// it is, so that gradients which wait for the optimizer still find it.
    pub(super) fn separate<B: Backend, L: Module<B>>(&mut self, layer: L) -> L {
        let shares = |id: &ParamId| self.taken.contains(id);
        if list_param_ids(&layer).iter().any(shares) {
            self.claim(layer)
        } else {
            layer
        }
    }

    /// Returns the identifier under which the joining layer owns the parameter `id`.
    fn own(&mut self, id: ParamId) -> ParamId {
        if self.taken.contains(&id) {
            // The default identifier is a new one.
            *self.renamed.entry(id).or_default()
        } else {
            id
        }
    }
}

impl<B: Backend> ModuleVisitor<B> for OwnParameters {
    /// Reserves a floating-point parameter.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        self.taken.insert(param.id);
    }

    /// Reserves an integer parameter.
    fn visit_int<const D: usize>(&mut self, param: &Param<Tensor<B, D, Int>>) {
        self.taken.insert(param.id);
    }

    /// Reserves a Boolean parameter.
    fn visit_bool<const D: usize>(&mut self, param: &Param<Tensor<B, D, Bool>>) {
        self.taken.insert(param.id);
    }
}

impl<B: Backend> ModuleMapper<B> for OwnParameters {
    /// Draws a pending parameter and gives it an identifier and a graph node of its own.
    ///
    /// The identifier alone does not tell whether the node is shared: a parameter
    /// made with `Param::from_tensor(weight.val())` has a new identifier and the
    /// weight's node. Every trainable leaf is therefore detached, which replaces its
    /// node and loses nothing, because a leaf has no history. A value that was
    /// computed from other parameters keeps its history unless it is a copy.
    ///
    /// Burn does not tell such a value from a frozen leaf. A frozen copy under a new
    /// identifier therefore keeps the node, and shares its gradient if it is unfrozen
    /// after it joined.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let value = param.val();
        if !self.taken.contains(&param.id) && !value.is_require_grad() {
            return param;
        }
        let (id, value, mapper) = param.consume();
        // Packed weights have no node, and detaching them would unpack them.
        let value = if value.dtype().is_float() {
            value.detach()
        } else {
            value
        };
        Param::from_mapped_value(self.own(id), value, mapper)
    }

    /// Draws a pending integer parameter and gives it an identifier of its own.
    fn map_int<const D: usize>(
        &mut self,
        param: Param<Tensor<B, D, Int>>,
    ) -> Param<Tensor<B, D, Int>> {
        let (id, value, mapper) = param.consume();
        Param::from_mapped_value(self.own(id), value, mapper)
    }

    /// Draws a pending Boolean parameter and gives it an identifier of its own.
    fn map_bool<const D: usize>(
        &mut self,
        param: Param<Tensor<B, D, Bool>>,
    ) -> Param<Tensor<B, D, Bool>> {
        let (id, value, mapper) = param.consume();
        Param::from_mapped_value(self.own(id), value, mapper)
    }
}

// Records.

/// What to do about a record of other layers.
pub(super) const SAME_LAYERS: &str =
    "add the same layers at the same places in the same order before loading them";

/// What to do about a matrix that is transposed in a record.
///
/// Burn stores a matrix of its column layout transposed, and a parameter knows how to
/// turn it for a record and back. The parameters that `valid()` and `from_inner()` make
/// lost that knowledge in Burn 0.21. If the matrix is square, nothing shows it.
const TRANSPOSED: &str = "one is the transpose of the other, as when only one of the two models was made with Burn's valid() or from_inner(); save and load the layers of the model that trains";

/// Loads `record` into a copy of `layer` that keeps the types of its parameters.
///
/// A recorder returns every floating-point parameter in the backend's default type,
/// whatever type it was saved in, and a layer computes in the type of its first
/// parameter. The loaded values are therefore converted to the type that the layer
/// has here.
///
/// # Errors
///
/// Returns the first parameter that differs in shape or is missing on one side, and what
/// to do about it, in words that follow the name of the layer.
pub(super) fn load<B: Backend, L: Module<B>>(
    layer: &L,
    record: L::Record,
) -> core::result::Result<L, String> {
    let expected = Inventory::of(layer);
    let loaded = layer.clone().load_record(record);
    let found = Inventory::of(&loaded);
    match first_difference(&expected.parameters, &found.parameters) {
        Some(difference) => Err(difference),
        None => Ok(loaded.map(&mut Precisions(expected.parameters.into_iter()))),
    }
}

/// One parameter of a layer, as a record has to provide it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Parameter {
    /// Names of the modules and the field that lead to it, joined by dots.
    path: String,
    /// Extents of the tensor.
    shape: Vec<usize>,
    /// Element type of the tensor.
    dtype: DType,
}

/// The parameters of a layer in the order in which Burn visits them.
#[derive(Debug, Default)]
struct Inventory {
    /// Names of the modules around the current parameter.
    path: Vec<String>,
    /// The parameters visited so far.
    parameters: Vec<Parameter>,
}

impl Inventory {
    /// Lists the parameters of `layer`.
    fn of<B: Backend>(layer: &impl Module<B>) -> Self {
        let mut inventory = Self::default();
        layer.visit(&mut inventory);
        inventory
    }

    /// Adds the parameter at the current path.
    fn push(&mut self, shape: Vec<usize>, dtype: DType) {
        self.parameters.push(Parameter {
            path: self.path.join("."),
            shape,
            dtype,
        });
    }
}

impl<B: Backend> ModuleVisitor<B> for Inventory {
    /// Appends the name of a module or field.
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.into());
    }

    /// Removes the name again.
    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }

    /// Lists a floating-point parameter.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        let value = param.val();
        self.push(value.dims().to_vec(), value.dtype());
    }

    /// Lists an integer parameter.
    fn visit_int<const D: usize>(&mut self, param: &Param<Tensor<B, D, Int>>) {
        let value = param.val();
        self.push(value.dims().to_vec(), value.dtype());
    }

    /// Lists a Boolean parameter.
    fn visit_bool<const D: usize>(&mut self, param: &Param<Tensor<B, D, Bool>>) {
        let value = param.val();
        self.push(value.dims().to_vec(), value.dtype());
    }
}

/// Says which of the `expected` parameters the record lacked or had in another shape.
///
/// `found` lists the parameters after loading: Burn removes an optional parameter
/// that the record lacks. Element types may differ. Returns `None` when all fit.
fn first_difference(expected: &[Parameter], found: &[Parameter]) -> Option<String> {
    expected.iter().enumerate().find_map(|(index, expected)| {
        let path = &expected.path;
        let Some(found) = found.get(index).filter(|found| found.path == *path) else {
            return Some(format!("the record has no parameter {path}; {SAME_LAYERS}"));
        };
        let (here, there) = (&expected.shape, &found.shape);
        let remedy = match (here.as_slice(), there.as_slice()) {
            _ if here == there => return None,
            ([rows, columns], [there_rows, there_columns])
                if [rows, columns] == [there_columns, there_rows] =>
            {
                TRANSPOSED
            }
            _ => SAME_LAYERS,
        };
        Some(format!(
            "{path} has the shape {here:?} here and {there:?} in the record; {remedy}"
        ))
    })
}

/// Converts floating-point parameters to the types listed for them, in visiting order.
struct Precisions(
    /// The remaining parameters with the types they should get.
    std::vec::IntoIter<Parameter>,
);

impl<B: Backend> ModuleMapper<B> for Precisions {
    /// Converts a parameter whose type differs and keeps it a trainable leaf if it was one.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let dtype = param.val().dtype();
        let wanted = self.0.next().map_or(dtype, |parameter| parameter.dtype);
        // Packed weights keep their packing.
        if wanted == dtype || !wanted.is_float() || !dtype.is_float() {
            return param;
        }
        let (id, value, mapper) = param.consume();
        let trainable = value.is_require_grad();
        let value = value.set_require_grad(false).cast(wanted);
        Param::from_mapped_value(id, value.set_require_grad(trainable), mapper)
    }

    /// Passes over an integer parameter.
    fn map_int<const D: usize>(
        &mut self,
        param: Param<Tensor<B, D, Int>>,
    ) -> Param<Tensor<B, D, Int>> {
        self.0.next();
        param
    }

    /// Passes over a Boolean parameter.
    fn map_bool<const D: usize>(
        &mut self,
        param: Param<Tensor<B, D, Bool>>,
    ) -> Param<Tensor<B, D, Bool>> {
        self.0.next();
        param
    }
}

#[cfg(all(test, feature = "flex"))]
#[path = "parameters_tests.rs"]
mod tests;
