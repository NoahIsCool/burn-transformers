//! Walking the projections of a model by name.
//!
//! Adapters are attached to projections, and files address projections by module
//! path, such as `model.layers.0.self_attn.q_proj`. [`ProjectionTree`] enumerates
//! the projections below a module together with their paths, once for reading and
//! once for changing them. A path is the chain of field names and list positions
//! that leads to the projection, the same names that Burn's visitors and records
//! use. Fields that are `None` are skipped, and lists count from zero.
//!
//! The order of a walk is the declaration order of the fields. It is the same for
//! both walks and for every model of one configuration.
//!
//! # Models of your own
//!
//! Implement the trait with [`projection_tree!`](crate::projection_tree), which
//! names the fields to descend into:
//!
//! ```
//! use burn::{module::Module, tensor::backend::Backend};
//! use transformers::{
//!     adapter::ModulePath, adapter::ProjectionTree, attention::GroupedQueryAttention,
//!     feed_forward::GatedFeedForward, projection_tree,
//! };
//!
//! #[derive(Module, Debug)]
//! struct Block<B: Backend> {
//!     attention: GroupedQueryAttention<B>,
//!     feed_forward: Option<GatedFeedForward<B>>,
//! }
//! projection_tree!(Block { attention, feed_forward });
//!
//! /// Lists the path of every projection of a block.
//! fn paths<B: Backend>(block: &Block<B>) -> transformers::Result<Vec<String>> {
//!     let mut paths = Vec::new();
//!     block.visit_projections(&ModulePath::root(), &mut |path, _| {
//!         paths.push(path.to_string());
//!         Ok(())
//!     })?;
//!     Ok(paths)
//! }
//! ```

use core::{fmt, marker::PhantomData};

use burn::{module::Module, tensor::backend::Backend};

use crate::{
    Result,
    attention::{DifferentialAttention, GroupedQueryAttention},
    delta_net::GatedDeltaNet,
    experiment::{ResidualBlock, RotaryAttention, WidthAdapter},
    feed_forward::{DenseFeedForward, GatedFeedForward},
    mamba2::Mamba2,
    mla::MultiLatentAttention,
    moe::SparseMoe,
    projection::Projection,
};

/// Position of a module below the module where a walk started.
///
/// A path links to its parent instead of owning text, so a walk allocates nothing
/// unless a visitor renders the path with [`ToString::to_string`].
#[derive(Clone, Copy)]
pub struct ModulePath<'a> {
    /// The enclosing module and this module's place in it; `None` for the start.
    step: Option<(&'a ModulePath<'a>, Step<'a>)>,
}

/// Place of a module within its parent.
#[derive(Clone, Copy)]
enum Step<'a> {
    /// A named field.
    Field(
        /// Name of the field.
        &'a str,
    ),
    /// An entry of a list of modules.
    Index(
        /// Position of the entry, counted from zero.
        usize,
    ),
}

impl<'a> ModulePath<'a> {
    /// Returns the empty path, where a walk starts.
    #[must_use]
    pub const fn root() -> Self {
        Self { step: None }
    }

    /// Returns the path of the field `name` of this module.
    #[must_use]
    pub const fn field(&'a self, name: &'a str) -> Self {
        Self {
            step: Some((self, Step::Field(name))),
        }
    }

    /// Returns the path of entry `index` of this list of modules.
    #[must_use]
    pub const fn index(&'a self, index: usize) -> Self {
        Self {
            step: Some((self, Step::Index(index))),
        }
    }
}

impl fmt::Display for ModulePath<'_> {
    /// Joins the steps from the start with dots; the empty path prints nothing.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some((parent, step)) = self.step else {
            return Ok(());
        };
        if parent.step.is_some() {
            write!(formatter, "{parent}.")?;
        }
        match step {
            Step::Field(name) => formatter.write_str(name),
            Step::Index(index) => write!(formatter, "{index}"),
        }
    }
}

impl fmt::Debug for ModulePath<'_> {
    /// Prints the joined path in quotes, like a string.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "\"{self}\"")
    }
}

/// Receives every projection of a reading walk with its path.
pub type ProjectionVisitor<'v, B> = dyn FnMut(&ModulePath<'_>, &Projection<B>) -> Result<()> + 'v;

/// Receives every projection of a changing walk with its path.
pub type ProjectionVisitorMut<'v, B> =
    dyn FnMut(&ModulePath<'_>, &mut Projection<B>) -> Result<()> + 'v;

/// Modules that can enumerate the projections below them.
///
/// Implement it with [`projection_tree!`](crate::projection_tree). Both methods
/// must visit the same projections in the same order under the same paths.
pub trait ProjectionTree<B: Backend> {
    /// Calls `visit` with every projection, whose paths start with `path`.
    ///
    /// # Errors
    ///
    /// Stops at the first error of `visit` and returns it.
    fn visit_projections(
        &self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitor<'_, B>,
    ) -> Result<()>;

    /// Calls `visit` with a mutable reference to every projection.
    ///
    /// # Errors
    ///
    /// Stops at the first error of `visit` and returns it. Projections visited
    /// before keep their changes.
    fn visit_projections_mut(
        &mut self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitorMut<'_, B>,
    ) -> Result<()>;
}

impl<B: Backend> ProjectionTree<B> for Projection<B> {
    /// Visits this projection under the given path.
    fn visit_projections(
        &self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitor<'_, B>,
    ) -> Result<()> {
        visit(path, self)
    }

    /// Visits this projection under the given path.
    fn visit_projections_mut(
        &mut self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitorMut<'_, B>,
    ) -> Result<()> {
        visit(path, self)
    }
}

impl<B: Backend> ProjectionTree<B> for PhantomData<B> {
    /// Visits nothing: the marker holds no parameters.
    fn visit_projections(
        &self,
        _path: &ModulePath<'_>,
        _visit: &mut ProjectionVisitor<'_, B>,
    ) -> Result<()> {
        Ok(())
    }

    /// Visits nothing: the marker holds no parameters.
    fn visit_projections_mut(
        &mut self,
        _path: &ModulePath<'_>,
        _visit: &mut ProjectionVisitorMut<'_, B>,
    ) -> Result<()> {
        Ok(())
    }
}

impl<B: Backend, T: ProjectionTree<B>> ProjectionTree<B> for Option<T> {
    /// Visits the module, if there is one, under the given path.
    fn visit_projections(
        &self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitor<'_, B>,
    ) -> Result<()> {
        self.iter()
            .try_for_each(|module| module.visit_projections(path, visit))
    }

    /// Visits the module, if there is one, under the given path.
    fn visit_projections_mut(
        &mut self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitorMut<'_, B>,
    ) -> Result<()> {
        self.iter_mut()
            .try_for_each(|module| module.visit_projections_mut(path, visit))
    }
}

impl<B: Backend, T: ProjectionTree<B>> ProjectionTree<B> for Vec<T> {
    /// Visits every entry under the given path extended by its position.
    fn visit_projections(
        &self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitor<'_, B>,
    ) -> Result<()> {
        self.iter()
            .enumerate()
            .try_for_each(|(index, module)| module.visit_projections(&path.index(index), visit))
    }

    /// Visits every entry under the given path extended by its position.
    fn visit_projections_mut(
        &mut self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitorMut<'_, B>,
    ) -> Result<()> {
        self.iter_mut()
            .enumerate()
            .try_for_each(|(index, module)| module.visit_projections_mut(&path.index(index), visit))
    }
}

/// Implements [`ProjectionTree`](crate::adapter::ProjectionTree) for a module.
///
/// `projection_tree!(Type { field, .. })` descends into the listed fields in the
/// listed order and extends the path by their names. Every listed field must
/// implement the trait itself, as projections, this crate's blocks, and options
/// and vectors of either do. `Type` takes one parameter, the Burn backend.
///
/// `projection_tree!(Type: Variant | ..)` does the same for an enum whose variants hold
/// one module each. The name of the variant becomes part of the path.
///
/// List every field that holds a projection. A forgotten one could not be adapted:
/// attaching an adapter to it reports an unknown module.
#[macro_export]
macro_rules! projection_tree {
    ($module:ident: $($variant:ident)|+) => {
        impl<B: ::burn::tensor::backend::Backend> $crate::adapter::ProjectionTree<B>
            for $module<B>
        {
            /// Descends into the module of the present variant.
            fn visit_projections(
                &self,
                path: &$crate::adapter::ModulePath<'_>,
                visit: &mut $crate::adapter::ProjectionVisitor<'_, B>,
            ) -> $crate::Result<()> {
                match self {
                    $(Self::$variant(module) => {
                        $crate::adapter::ProjectionTree::visit_projections(
                            module,
                            &path.field(stringify!($variant)),
                            visit,
                        )
                    })*
                }
            }

            /// Descends into the module of the present variant.
            fn visit_projections_mut(
                &mut self,
                path: &$crate::adapter::ModulePath<'_>,
                visit: &mut $crate::adapter::ProjectionVisitorMut<'_, B>,
            ) -> $crate::Result<()> {
                match self {
                    $(Self::$variant(module) => {
                        $crate::adapter::ProjectionTree::visit_projections_mut(
                            module,
                            &path.field(stringify!($variant)),
                            visit,
                        )
                    })*
                }
            }
        }
    };
    ($module:ident { $($field:ident),* $(,)? }) => {
        impl<B: ::burn::tensor::backend::Backend> $crate::adapter::ProjectionTree<B>
            for $module<B>
        {
            /// Descends into every field that holds projections.
            fn visit_projections(
                &self,
                path: &$crate::adapter::ModulePath<'_>,
                visit: &mut $crate::adapter::ProjectionVisitor<'_, B>,
            ) -> $crate::Result<()> {
                $($crate::adapter::ProjectionTree::visit_projections(
                    &self.$field,
                    &path.field(stringify!($field)),
                    visit,
                )?;)*
                Ok(())
            }

            /// Descends into every field that holds projections.
            fn visit_projections_mut(
                &mut self,
                path: &$crate::adapter::ModulePath<'_>,
                visit: &mut $crate::adapter::ProjectionVisitorMut<'_, B>,
            ) -> $crate::Result<()> {
                $($crate::adapter::ProjectionTree::visit_projections_mut(
                    &mut self.$field,
                    &path.field(stringify!($field)),
                    visit,
                )?;)*
                Ok(())
            }
        }
    };
}

// Shared components.

projection_tree!(GroupedQueryAttention {
    q_proj,
    k_proj,
    v_proj,
    o_proj
});
projection_tree!(DifferentialAttention {
    q_proj,
    k_proj,
    v_proj,
    o_proj
});
projection_tree!(RotaryAttention { attention });
projection_tree!(MultiLatentAttention {
    q_proj,
    q_a_proj,
    q_b_proj,
    kv_a_proj_with_mqa,
    kv_b_proj,
    o_proj,
});
projection_tree!(GatedDeltaNet {
    in_proj_qkv,
    in_proj_z,
    in_proj_b,
    in_proj_a,
    out_proj,
});
projection_tree!(Mamba2 { in_proj, out_proj });
projection_tree!(DenseFeedForward { up_proj, down_proj });
projection_tree!(GatedFeedForward {
    gate_proj,
    up_proj,
    down_proj
});
projection_tree!(SparseMoe {
    router,
    routed,
    shared,
    shared_expert_gate,
});

impl<B, M, F> ProjectionTree<B> for ResidualBlock<B, M, F>
where
    B: Backend,
    M: Module<B> + ProjectionTree<B>,
    F: Module<B> + ProjectionTree<B>,
{
    /// Descends into the mixer, then into the feed-forward layer.
    fn visit_projections(
        &self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitor<'_, B>,
    ) -> Result<()> {
        self.mixer.visit_projections(&path.field("mixer"), visit)?;
        self.feed_forward
            .visit_projections(&path.field("feed_forward"), visit)
    }

    /// Descends into the mixer, then into the feed-forward layer.
    fn visit_projections_mut(
        &mut self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitorMut<'_, B>,
    ) -> Result<()> {
        self.mixer
            .visit_projections_mut(&path.field("mixer"), visit)?;
        self.feed_forward
            .visit_projections_mut(&path.field("feed_forward"), visit)
    }
}

impl<B, T> ProjectionTree<B> for WidthAdapter<B, T>
where
    B: Backend,
    T: Module<B> + ProjectionTree<B>,
{
    /// Descends into both boundary projections and the module between them.
    fn visit_projections(
        &self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitor<'_, B>,
    ) -> Result<()> {
        self.input_projection
            .visit_projections(&path.field("input_projection"), visit)?;
        self.transform
            .visit_projections(&path.field("transform"), visit)?;
        self.output_projection
            .visit_projections(&path.field("output_projection"), visit)
    }

    /// Descends into both boundary projections and the module between them.
    fn visit_projections_mut(
        &mut self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitorMut<'_, B>,
    ) -> Result<()> {
        self.input_projection
            .visit_projections_mut(&path.field("input_projection"), visit)?;
        self.transform
            .visit_projections_mut(&path.field("transform"), visit)?;
        self.output_projection
            .visit_projections_mut(&path.field("output_projection"), visit)
    }
}

#[cfg(test)]
#[path = "tree_tests.rs"]
mod tests;
