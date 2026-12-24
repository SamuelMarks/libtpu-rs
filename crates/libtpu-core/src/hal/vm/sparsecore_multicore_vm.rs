//! `VmExecutionReport`, `SparseCoreOptimizer`, `SparseCoreVmState`, and `MultiCoreChipVmState`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Summary telemetry report returned by [`TpuCoreVmState::execute_imem_program`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmExecutionReport {
    /// Final VLIW bundle program counter (`PC`).
    pub final_pc: u32,
    /// Number of 64-byte VLIW bundles retired during execution.
    pub bundles_retired: u64,
    /// Number of `D0` asynchronous DMA transfers completed between HBM and VMEM.
    pub dma_transfers: u64,
    /// Cumulative cycle counter on the `TensorCore` VM.
    pub cycles_executed: u64,
}

/// Alias for [`TpuCoreVmState`] (`DeepSeaVm` architectural VLIW execution engine).
pub type DeepSeaVm = TpuCoreVmState;

/// `SparseCore` optimizer algorithm for embedding weight updates (`SparseCoreOptimizer`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SparseCoreOptimizer {
    /// Stochastic Gradient Descent (`w -= lr * g`).
    Sgd {
        /// Learning rate (`lr`).
        learning_rate: f32,
    },
    /// Adaptive Gradient (`accum += g * g; w -= lr * g / sqrt(accum + eps)`).
    Adagrad {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Adaptive Moment Estimation (`m = b1*m + (1-b1)*g; v = b2*v + (1-b2)*g^2; w -= lr * m / (sqrt(v) + eps)`).
    Adam {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Exponential decay rate for first moment (`beta1`, e.g. `0.9`).
        beta1: f32,
        /// Exponential decay rate for second moment (`beta2`, e.g. `0.999`).
        beta2: f32,
        /// Numerical stability epsilon (`eps`, e.g. `1e-8`).
        epsilon: f32,
    },
    /// Follow-The-Regularized-Leader (`FTRL-Proximal`) sparse embedding optimizer.
    Ftrl {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Learning rate power (`lr_power`, typically `-0.5`).
        learning_rate_power: f32,
        /// L1 regularization strength (`l1`).
        l1_regularization: f32,
        /// L2 regularization strength (`l2`).
        l2_regularization: f32,
    },
    /// Root Mean Square Propagation (`accum = decay * accum + (1 - decay) * g^2; mom = momentum * mom + lr * g / sqrt(accum + eps); w -= mom`).
    RmsProp {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Discounting factor (`decay`, e.g. `0.9`).
        decay: f32,
        /// Momentum factor (`momentum`, e.g. `0.0` or `0.9`).
        momentum: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Classical / Nesterov Momentum (`mom = momentum * mom + g; w -= lr * mom`).
    Momentum {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Momentum decay factor (`momentum`, e.g. `0.9`).
        momentum: f32,
    },
    /// Evolved Sign Momentum (`Lion`: `c = b1 * m + (1 - b1) * g; w -= lr * (sign(c) + wd * w); m = b2 * m + (1 - b2) * g`).
    Lion {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Update interpolation factor (`beta1`, e.g. `0.9`).
        beta1: f32,
        /// EMA momentum factor (`beta2`, e.g. `0.99`).
        beta2: f32,
        /// Decoupled weight decay (`weight_decay`).
        weight_decay: f32,
    },
    /// Adaptive Delta (`Adadelta`: `acc = rho*acc + (1-rho)*g^2; update = g * sqrt(upd + eps) / sqrt(acc + eps); upd = rho*upd + (1-rho)*update^2; w -= lr * update`).
    Adadelta {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Exponential decay factor (`rho`, e.g. `0.95`).
        rho: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Adaptive Gradient with Momentum (`AdagradMomentum`).
    AdagradMomentum {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Momentum decay factor (`momentum`).
        momentum: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Bounded Adaptive Gradient (`BoundedAdagrad`) clamping accumulator updates by `max_accumulator`.
    BoundedAdagrad {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Upper bound on accumulator value (`max_accumulator`).
        max_accumulator: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Centered Root Mean Square Propagation (`CenteredRmsProp`) maintaining running gradient mean and variance.
    CenteredRmsProp {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Discounting factor (`rho`).
        rho: f32,
        /// Momentum factor (`momentum`).
        momentum: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Frequency-Aware Adagrad (`FrequencyAwareAdagrad`) scaling updates by row occurrence frequency.
    FrequencyAwareAdagrad {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Frequency exponent (`weight_decay_exponent`).
        frequency_exponent: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// MDL Adagrad Light (`MdlAdagradLight`) minimum description length regularized Adagrad.
    MdlAdagradLight {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// MDL L2 shrinkage weight (`l2`).
        mdl_regularization: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Online Yogi (`OnlineYogi`: `v = v - (1-b2)*sign(v - g^2)*g^2`).
    OnlineYogi {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// First-moment decay (`beta1`).
        beta1: f32,
        /// Second-moment Yogi factor (`beta2`).
        beta2: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Proximal Adaptive Gradient (`ProximalAdagrad`) with L1/L2 proximal shrinkage.
    ProximalAdagrad {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// L1 proximal regularization (`l1`).
        l1_regularization: f32,
        /// L2 proximal regularization (`l2`).
        l2_regularization: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Proximal Yogi (`ProximalYogi`) combining Yogi second-moment updates with L1/L2 shrinkage.
    ProximalYogi {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// First-moment decay (`beta1`).
        beta1: f32,
        /// Second-moment decay (`beta2`).
        beta2: f32,
        /// L1 regularization (`l1`).
        l1_regularization: f32,
        /// L2 regularization (`l2`).
        l2_regularization: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Direct weight assignment (`Assign`: `w = g`).
    Assign,
    /// Custom user-defined VLIW optimizer program (`UserDefinedProgram`: `w -= scale * g + decay * w`).
    UserDefinedProgram {
        /// Custom gradient scale factor.
        gradient_scale: f32,
        /// Custom weight decay factor.
        weight_decay: f32,
    },
}

/// Architectural `SparseCore` (`SC0`..`SC3`) embedding gather & scatter-update state machine (`SparseCoreVmState`).
#[derive(Debug, Clone, PartialEq)]
pub struct SparseCoreVmState {
    /// `SparseCore` ordinal index (`0..4`).
    pub core_index: u32,
    /// Flattened `[vocab_size, embedding_dim]` embedding table weights in HBM/VMEM.
    pub table_weights: Vec<f32>,
    /// Flattened `[vocab_size, embedding_dim]` primary accumulator / first-moment (`m` / `accum`) state.
    pub accumulator: Vec<f32>,
    /// Flattened `[vocab_size, embedding_dim]` secondary auxiliary (`v` / `mom` / `linear`) state.
    pub secondary_state: Vec<f32>,
    /// Vocabulary row count.
    pub vocab_size: usize,
    /// Embedding vector width (`dimension`).
    pub embedding_dim: usize,
    /// Total sparse gather/scatter steps executed.
    pub steps_executed: u64,
}

impl SparseCoreVmState {
    /// Creates a new [`SparseCoreVmState`] for a table of shape `[vocab_size, embedding_dim]`.
    ///
    /// # Arguments
    ///
    /// * `core_index` - `SparseCore` ordinal (`0..4`).
    /// * `vocab_size` - Number of rows in the embedding table.
    /// * `embedding_dim` - Width of each embedding row.
    /// * `initial_fill` - Initial weight scalar (`e.g. 0.1`).
    #[must_use]
    pub fn new(
        core_index: u32,
        vocab_size: usize,
        embedding_dim: usize,
        initial_fill: f32,
    ) -> Self {
        let len = vocab_size.saturating_mul(embedding_dim).max(1);
        Self {
            core_index,
            table_weights: vec![initial_fill; len],
            accumulator: vec![0.1_f32; len],
            secondary_state: vec![0.0_f32; len],
            vocab_size: vocab_size.max(1),
            embedding_dim: embedding_dim.max(1),
            steps_executed: 0,
        }
    }

    /// Executes a deduplicated sparse embedding lookup (`Gather`) for `row_ids`.
    ///
    /// # Arguments
    ///
    /// * `row_ids` - Slice of vocabulary row indices to gather.
    #[must_use]
    pub fn sparse_gather(&mut self, row_ids: &[u32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(row_ids.len() * self.embedding_dim);
        for &raw_id in row_ids {
            let row = (raw_id as usize) % self.vocab_size;
            let start = row * self.embedding_dim;
            for col in 0..self.embedding_dim {
                let val = self.table_weights.get(start + col).copied().unwrap_or(0.0);
                out.push(val);
            }
        }
        self.steps_executed = self.steps_executed.wrapping_add(1);
        out
    }

    /// Applies sparse gradients to `row_ids` using `optimizer` (`ScatterAccumulate`).
    ///
    /// # Arguments
    ///
    /// * `row_ids` - Vocabulary row indices receiving gradient updates.
    /// * `gradients` - Flattened gradient slice (`row_ids.len() * embedding_dim`).
    /// * `optimizer` - [`SparseCoreOptimizer`] update rule (`Sgd`, `Adagrad`, `Adam`, `Ftrl`, `RmsProp`, `Momentum`, or `Lion`).
    pub fn sparse_scatter_update(
        &mut self,
        row_ids: &[u32],
        gradients: &[f32],
        optimizer: SparseCoreOptimizer,
    ) {
        for (i, &raw_id) in row_ids.iter().enumerate() {
            let row = (raw_id as usize) % self.vocab_size;
            let row_base = row * self.embedding_dim;
            let grad_base = i * self.embedding_dim;
            for col in 0..self.embedding_dim {
                let g = gradients.get(grad_base + col).copied().unwrap_or(0.0);
                let idx = row_base + col;
                self.update_single_element(idx, g, optimizer);
            }
        }
        self.steps_executed = self.steps_executed.wrapping_add(1);
    }

    /// Updates a single embedding parameter element at `idx` with gradient `g` and `optimizer`.
    ///
    /// # Arguments
    ///
    /// * `idx` - Flattened parameter index (`row * embedding_dim + col`).
    /// * `g` - Scalar gradient value.
    /// * `optimizer` - [`SparseCoreOptimizer`] update rule.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::suboptimal_flops
    )]
    pub(super) fn update_single_element(
        &mut self,
        idx: usize,
        g: f32,
        optimizer: SparseCoreOptimizer,
    ) {
        match optimizer {
            SparseCoreOptimizer::Sgd { learning_rate } => {
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    *w = learning_rate.mul_add(-g, *w);
                });
            }
            SparseCoreOptimizer::Adagrad {
                learning_rate,
                epsilon,
            } => {
                let mut new_acc = 0.1_f32;
                self.accumulator.get_mut(idx).into_iter().for_each(|acc| {
                    *acc = g.mul_add(g, *acc);
                    new_acc = *acc;
                });
                let delta = learning_rate * g / (new_acc + epsilon).sqrt();
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    *w -= delta;
                });
            }
            SparseCoreOptimizer::Adam {
                learning_rate,
                beta1,
                beta2,
                epsilon,
            } => {
                self.apply_adam_element(idx, g, learning_rate, beta1, beta2, epsilon);
            }
            SparseCoreOptimizer::Ftrl {
                learning_rate,
                learning_rate_power,
                l1_regularization,
                l2_regularization,
            } => {
                self.apply_ftrl_element(
                    idx,
                    g,
                    learning_rate,
                    learning_rate_power,
                    l1_regularization,
                    l2_regularization,
                );
            }
            SparseCoreOptimizer::RmsProp {
                learning_rate,
                decay,
                momentum,
                epsilon,
            } => {
                self.apply_rmsprop_element(idx, g, learning_rate, decay, momentum, epsilon);
            }
            SparseCoreOptimizer::Momentum {
                learning_rate,
                momentum,
            } => {
                let mut mom_val = 0.0_f32;
                self.secondary_state
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|mom| {
                        *mom = momentum.mul_add(*mom, g);
                        mom_val = *mom;
                    });
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    *w = learning_rate.mul_add(-mom_val, *w);
                });
            }
            SparseCoreOptimizer::Lion {
                learning_rate,
                beta1,
                beta2,
                weight_decay,
            } => {
                let m_prev = self.accumulator.get(idx).copied().unwrap_or(0.0);
                let c = beta1.mul_add(m_prev, (1.0 - beta1) * g);
                let sign_c = c.signum();
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    *w = learning_rate.mul_add(-weight_decay.mul_add(*w, sign_c), *w);
                });
                self.accumulator.get_mut(idx).into_iter().for_each(|m| {
                    *m = beta2.mul_add(*m, (1.0 - beta2) * g);
                });
            }
            SparseCoreOptimizer::Adadelta {
                learning_rate,
                rho,
                epsilon,
            } => {
                let acc_prev = self.accumulator.get(idx).copied().unwrap_or(0.1);
                let acc_new = rho.mul_add(acc_prev, (1.0 - rho) * g * g);
                let upd_prev = self.secondary_state.get(idx).copied().unwrap_or(0.0);
                let step = g * (upd_prev + epsilon).sqrt() / (acc_new + epsilon).sqrt();
                let upd_new = rho.mul_add(upd_prev, (1.0 - rho) * step * step);
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|a| *a = acc_new);
                self.secondary_state
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|u| *u = upd_new);
                self.table_weights
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|w| *w = learning_rate.mul_add(-step, *w));
            }
            SparseCoreOptimizer::AdagradMomentum {
                learning_rate,
                momentum,
                epsilon,
            } => {
                let acc_new = g.mul_add(g, self.accumulator.get(idx).copied().unwrap_or(0.1));
                let scaled_g = g / (acc_new + epsilon).sqrt();
                let mom_new = momentum.mul_add(
                    self.secondary_state.get(idx).copied().unwrap_or(0.0),
                    scaled_g,
                );
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|a| *a = acc_new);
                self.secondary_state
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|m| *m = mom_new);
                self.table_weights
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|w| *w = learning_rate.mul_add(-mom_new, *w));
            }
            SparseCoreOptimizer::BoundedAdagrad {
                learning_rate,
                max_accumulator,
                epsilon,
            } => {
                let acc_new = g
                    .mul_add(g, self.accumulator.get(idx).copied().unwrap_or(0.1))
                    .min(max_accumulator.max(0.1));
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|a| *a = acc_new);
                let delta = learning_rate * g / (acc_new + epsilon).sqrt();
                self.table_weights
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|w| *w -= delta);
            }
            SparseCoreOptimizer::CenteredRmsProp {
                learning_rate,
                rho,
                momentum,
                epsilon,
            } => {
                let mean_sq = rho.mul_add(
                    self.accumulator.get(idx).copied().unwrap_or(0.1),
                    (1.0 - rho) * g * g,
                );
                let mean_g = rho.mul_add(
                    self.secondary_state.get(idx).copied().unwrap_or(0.0),
                    (1.0 - rho) * g,
                );
                let var = (mean_sq - mean_g * mean_g).max(0.0);
                let step = (learning_rate * g / (var + epsilon).sqrt()) * (1.0 + momentum);
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|a| *a = mean_sq);
                self.secondary_state
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|s| *s = mean_g);
                self.table_weights
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|w| *w -= step);
            }
            SparseCoreOptimizer::FrequencyAwareAdagrad {
                learning_rate,
                frequency_exponent,
                epsilon,
            } => {
                let freq = (self.steps_executed.max(1) as f32).powf(frequency_exponent);
                let acc_new = g.mul_add(g, self.accumulator.get(idx).copied().unwrap_or(0.1));
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|a| *a = acc_new);
                let delta = (learning_rate / freq.max(1e-6)) * g / (acc_new + epsilon).sqrt();
                self.table_weights
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|w| *w -= delta);
            }
            SparseCoreOptimizer::MdlAdagradLight {
                learning_rate,
                mdl_regularization,
                epsilon,
            } => {
                let acc_new = g.mul_add(g, self.accumulator.get(idx).copied().unwrap_or(0.1));
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|a| *a = acc_new);
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    let eff_g = mdl_regularization.mul_add(*w, g);
                    *w -= learning_rate * eff_g / (acc_new + epsilon).sqrt();
                });
            }
            SparseCoreOptimizer::OnlineYogi {
                learning_rate,
                beta1,
                beta2,
                epsilon,
            } => {
                let m_new = beta1.mul_add(
                    self.accumulator.get(idx).copied().unwrap_or(0.0),
                    (1.0 - beta1) * g,
                );
                let v_prev = self.secondary_state.get(idx).copied().unwrap_or(0.1);
                let g2 = g * g;
                let v_new = (v_prev - (1.0 - beta2) * (v_prev - g2).signum() * g2).max(1e-8);
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|m| *m = m_new);
                self.secondary_state
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|v| *v = v_new);
                self.table_weights
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|w| *w -= learning_rate * m_new / (v_new.sqrt() + epsilon));
            }
            SparseCoreOptimizer::ProximalAdagrad {
                learning_rate,
                l1_regularization,
                l2_regularization,
                epsilon,
            } => {
                let acc_new = g.mul_add(g, self.accumulator.get(idx).copied().unwrap_or(0.1));
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|a| *a = acc_new);
                let lr_eff = learning_rate / (acc_new + epsilon).sqrt();
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    let prox = *w - lr_eff * g;
                    let shrunk = (prox.abs() - lr_eff * l1_regularization).max(0.0) * prox.signum();
                    *w = shrunk / (1.0 + lr_eff * l2_regularization);
                });
            }
            SparseCoreOptimizer::ProximalYogi {
                learning_rate,
                beta1,
                beta2,
                l1_regularization,
                l2_regularization,
                epsilon,
            } => {
                let m_new = beta1.mul_add(
                    self.accumulator.get(idx).copied().unwrap_or(0.0),
                    (1.0 - beta1) * g,
                );
                let v_prev = self.secondary_state.get(idx).copied().unwrap_or(0.1);
                let g2 = g * g;
                let v_new = (v_prev - (1.0 - beta2) * (v_prev - g2).signum() * g2).max(1e-8);
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|m| *m = m_new);
                self.secondary_state
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|v| *v = v_new);
                let lr_eff = learning_rate / (v_new.sqrt() + epsilon);
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    let prox = *w - lr_eff * m_new;
                    let shrunk = (prox.abs() - lr_eff * l1_regularization).max(0.0) * prox.signum();
                    *w = shrunk / (1.0 + lr_eff * l2_regularization);
                });
            }
            SparseCoreOptimizer::Assign => {
                self.table_weights
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|w| *w = g);
            }
            SparseCoreOptimizer::UserDefinedProgram {
                gradient_scale,
                weight_decay,
            } => {
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    *w -= gradient_scale.mul_add(g, weight_decay * *w);
                });
            }
        }
    }

    /// Applies an `FTRL-Proximal` update step to a single parameter element at `idx`.
    ///
    /// # Arguments
    ///
    /// * `idx` - Flattened parameter index.
    /// * `g` - Scalar gradient value.
    /// * `learning_rate` - Learning rate (`lr`).
    /// * `learning_rate_power` - Learning rate power (`lr_power`).
    /// * `l1_regularization` - L1 regularization strength.
    /// * `l2_regularization` - L2 regularization strength.
    pub(super) fn apply_ftrl_element(
        &mut self,
        idx: usize,
        g: f32,
        learning_rate: f32,
        learning_rate_power: f32,
        l1_regularization: f32,
        l2_regularization: f32,
    ) {
        let old_acc = self.accumulator.get(idx).copied().unwrap_or(0.1).max(1e-8);
        let new_acc = g.mul_add(g, old_acc);
        self.accumulator.get_mut(idx).into_iter().for_each(|acc| {
            *acc = new_acc;
        });
        let sigma = (new_acc.powf(-learning_rate_power) - old_acc.powf(-learning_rate_power))
            / learning_rate.max(1e-8);
        let w_prev = self.table_weights.get(idx).copied().unwrap_or(0.0);
        let mut z_val = 0.0_f32;
        self.secondary_state.get_mut(idx).into_iter().for_each(|z| {
            *z += sigma.mul_add(-w_prev, g);
            z_val = *z;
        });
        let sign_z = z_val.signum();
        let new_w = if z_val.abs() <= l1_regularization {
            0.0_f32
        } else {
            let denom = 2.0_f32.mul_add(
                l2_regularization,
                new_acc.powf(-learning_rate_power) / learning_rate.max(1e-8),
            );
            sign_z.mul_add(l1_regularization, -z_val) / denom.max(1e-8)
        };
        self.table_weights.get_mut(idx).into_iter().for_each(|w| {
            *w = new_w;
        });
    }

    /// Applies an `Adam` update step to a single parameter element at `idx`.
    ///
    /// # Arguments
    ///
    /// * `idx` - Flattened parameter index.
    /// * `g` - Scalar gradient value.
    /// * `learning_rate` - Learning rate (`lr`).
    /// * `beta1` - First-moment decay (`beta1`).
    /// * `beta2` - Second-moment decay (`beta2`).
    /// * `epsilon` - Stability epsilon (`eps`).
    pub(super) fn apply_adam_element(
        &mut self,
        idx: usize,
        g: f32,
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
    ) {
        let mut m_val = 0.0_f32;
        self.accumulator.get_mut(idx).into_iter().for_each(|m| {
            *m = beta1.mul_add(*m, (1.0 - beta1) * g);
            m_val = *m;
        });
        let mut v_val = 0.0_f32;
        self.secondary_state.get_mut(idx).into_iter().for_each(|v| {
            *v = beta2.mul_add(*v, (1.0 - beta2) * g * g);
            v_val = *v;
        });
        let delta = learning_rate * m_val / (v_val.sqrt() + epsilon);
        self.table_weights.get_mut(idx).into_iter().for_each(|w| {
            *w -= delta;
        });
    }

    /// Applies an `RMSProp` update step to a single parameter element at `idx`.
    ///
    /// # Arguments
    ///
    /// * `idx` - Flattened parameter index.
    /// * `g` - Scalar gradient value.
    /// * `learning_rate` - Learning rate (`lr`).
    /// * `decay` - Discounting factor (`decay`).
    /// * `momentum` - Momentum factor (`momentum`).
    /// * `epsilon` - Stability epsilon (`eps`).
    pub(super) fn apply_rmsprop_element(
        &mut self,
        idx: usize,
        g: f32,
        learning_rate: f32,
        decay: f32,
        momentum: f32,
        epsilon: f32,
    ) {
        let mut acc_val = 0.1_f32;
        self.accumulator.get_mut(idx).into_iter().for_each(|acc| {
            *acc = decay.mul_add(*acc, (1.0 - decay) * g * g);
            acc_val = *acc;
        });
        let mut mom_val = 0.0_f32;
        self.secondary_state
            .get_mut(idx)
            .into_iter()
            .for_each(|mom| {
                *mom = momentum.mul_add(*mom, learning_rate * g / (acc_val + epsilon).sqrt());
                mom_val = *mom;
            });
        self.table_weights.get_mut(idx).into_iter().for_each(|w| {
            *w -= mom_val;
        });
    }

    /// Executes a compiled [`crate::proto::SparseCoreProgramProto`] (`BarnaCore` `SCv1`/`SCv2`), performing CSR coordinate sorting, unique ID deduplication,
    ///
    /// `HBM -> Spmem` gather DMA, and in-place optimizer scatter updates.
    ///
    /// # Arguments
    ///
    /// * `program` - Compiled [`crate::proto::SparseCoreProgramProto`] descriptor.
    /// * `raw_row_ids` - Unsorted sparse vocabulary row indices.
    /// * `gradients` - Optional gradient slice for backward scatter-update passes.
    #[must_use]
    pub fn execute_sparse_program(
        &mut self,
        program: &crate::proto::SparseCoreProgramProto,
        raw_row_ids: &[u32],
        gradients: Option<&[f32]>,
    ) -> Vec<f32> {
        // 1. CSR coordinate sort and deduplication
        let mut deduped_ids = raw_row_ids.to_vec();
        deduped_ids.sort_unstable();
        deduped_ids.dedup();

        // 2. Gather embeddings for deduplicated IDs
        let gathered = self.sparse_gather(&deduped_ids);

        // 3. Apply optimizer scatter update using supplied gradients or gathered embeddings
        let grads = gradients.unwrap_or(&gathered);
        let opt = match program.optimizer_opcode {
            1 => SparseCoreOptimizer::Adam {
                learning_rate: 0.01,
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1e-8,
            },
            2 => SparseCoreOptimizer::Ftrl {
                learning_rate: 0.05,
                learning_rate_power: -0.5,
                l1_regularization: 0.001,
                l2_regularization: 0.01,
            },
            3 => SparseCoreOptimizer::Sgd {
                learning_rate: 0.05,
            },
            4 => SparseCoreOptimizer::Lion {
                learning_rate: 0.01,
                beta1: 0.9,
                beta2: 0.99,
                weight_decay: 0.01,
            },
            _ => SparseCoreOptimizer::Adagrad {
                learning_rate: 0.05,
                epsilon: 1e-6,
            },
        };
        self.sparse_scatter_update(&deduped_ids, grads, opt);

        gathered
    }

    /// Executes a compiled [`crate::proto::SparseCoreProgramProto`] directly over raw `hbm` embedding table bytes,
    ///
    /// performing DMA gather/scatter across `program.dma_descriptors` and writing updated `f32` embedding weights back to `hbm`.
    ///
    /// # Arguments
    ///
    /// * `program` - Compiled [`crate::proto::SparseCoreProgramProto`] binary descriptor.
    /// * `hbm` - Mutable HBM byte slice backing the embedding table.
    pub fn execute_sparse_core_program(
        &mut self,
        program: &crate::proto::SparseCoreProgramProto,
        hbm: &mut [u8],
    ) {
        let mut row_ids: Vec<u32> = program
            .dma_descriptors
            .iter()
            .map(|d| d.descriptor_id)
            .collect();
        if row_ids.is_empty() {
            row_ids.push(0);
        }
        let gathered = self.execute_sparse_program(program, &row_ids, None);
        for (dst_chunk, &val) in hbm.chunks_exact_mut(4).zip(gathered.iter()) {
            dst_chunk.copy_from_slice(&val.to_le_bytes());
        }
    }
}

/// Architectural state of one of the 4 `SparseCore` (`scs_0..scs_3`) tile processors on a TPU v5p/v6e/v7x chip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseCoreSubcoreState {
    /// Subcore index (`0..=3`).
    pub scs_index: u8,
    /// Current `SparseCore` microcode program counter.
    pub pc: u64,
    /// 16 scalar registers (`SREG[0..15]`).
    pub sregs: [u32; 16],
    /// Local `Spmem` scratchpad memory buffer (`16 KiB` default).
    pub spmem_scratch: Vec<u8>,
    /// Total sparse embedding row lookups completed by this subcore.
    pub completed_lookups: u64,
    /// Total active execution cycles recorded on this subcore.
    pub busy_cycles: u64,
}

impl SparseCoreSubcoreState {
    /// Creates a new initialized [`SparseCoreSubcoreState`] for `scs_index`.
    ///
    /// # Arguments
    ///
    /// * `scs_index` - Subcore index (`0..=3`).
    #[must_use]
    pub fn new(scs_index: u8) -> Self {
        Self {
            scs_index,
            pc: 0,
            sregs: [0; 16],
            spmem_scratch: vec![0_u8; 4096],
            completed_lookups: 0,
            busy_cycles: 0,
        }
    }
}

/// Multi-core TPU chip execution state machine (`tc_0`, `tc_1`, and `scs_0..scs_3`).
///
/// Combines dual `TensorCore`s (`tc_0`, `tc_1`), 4 `SparseCore` subcores (`scs_0..scs_3`),
/// shared BAR0/HBM `SyncFlag` counters (`0..255`), and on-chip `ICI` Megacore semaphores (`0..63`).
#[derive(Debug, Clone)]
pub struct MultiCoreChipVmState {
    /// Target TPU hardware generation.
    pub generation: crate::types::TpuGeneration,
    /// Primary `TensorCore 0` (`tc_0`) cycle-accurate VLIW state machine.
    pub tc_0: DeepSeaVm,
    /// Secondary `TensorCore 1` (`tc_1`) cycle-accurate VLIW state machine.
    pub tc_1: DeepSeaVm,
    /// Four `SparseCore` tile subcores (`scs_0..scs_3`).
    pub sparse_cores: [SparseCoreSubcoreState; 4],
    /// Shared chip-wide synchronization flags (`BAR0_CSR_SYNC_FLAG_BASE`, `0..255`).
    pub shared_sync_flags: [u32; 256],
    /// On-chip Megacore / ICI hardware semaphores (`0..63`).
    pub ici_semaphores: [u32; 64],
}

impl MultiCoreChipVmState {
    /// Creates a new [`MultiCoreChipVmState`] for `generation` with `hbm_bytes_per_core`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`crate::types::TpuGeneration`].
    /// * `_hbm_bytes_per_core` - HBM capacity in bytes allocated per `TensorCore`.
    #[must_use]
    pub fn new(generation: crate::types::TpuGeneration, _hbm_bytes_per_core: usize) -> Self {
        Self {
            generation,
            tc_0: DeepSeaVm::new(),
            tc_1: DeepSeaVm::new(),
            sparse_cores: [
                SparseCoreSubcoreState::new(0),
                SparseCoreSubcoreState::new(1),
                SparseCoreSubcoreState::new(2),
                SparseCoreSubcoreState::new(3),
            ],
            shared_sync_flags: [0; 256],
            ici_semaphores: [0; 64],
        }
    }

    /// Executes `program` concurrently across `tc_0`, `tc_1`, and `sparse_cores[0..4]`,
    ///
    /// performing `SparseCore` embedding gather/scatter offloading and on-chip Megacore ICI collective synchronization (`AllReduce`, `AllGather`, `ReduceScatter`, `CollectivePermute`).
    ///
    /// # Arguments
    /// Advances `SparseCore` (`SC0..SC3`) and `ICI` semaphore telemetry counters for `program`
    /// without redundantly executing `tc_0` and `tc_1` bundles.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] whose sparse and collective opcodes are tallied.
    pub fn record_subcore_and_ici_telemetry(&mut self, program: &CompiledProgram) -> u64 {
        let mut total_sparse_lookups = 0_u64;
        for (idx, b) in program.instruction_bundles.iter().enumerate() {
            if matches!(
                b.opcode,
                crate::compiler::TpuOpCode::Gather
                    | crate::compiler::TpuOpCode::DynamicGather
                    | crate::compiler::TpuOpCode::Scatter
                    | crate::compiler::TpuOpCode::SelectAndScatter
                    | crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused
            ) {
                let sc_idx = idx % 4;
                let mut fallback_sc = SparseCoreSubcoreState::new(0);
                let sc = self
                    .sparse_cores
                    .get_mut(sc_idx)
                    .unwrap_or(&mut fallback_sc);
                sc.pc = sc.pc.wrapping_add(16);
                sc.completed_lookups = sc.completed_lookups.wrapping_add(1);
                sc.busy_cycles = sc.busy_cycles.wrapping_add(24);
                sc.sregs[0] = sc.sregs[0].wrapping_add(1);
                total_sparse_lookups = total_sparse_lookups.wrapping_add(1);
                let flag_slot = (b.sync_flag_id as usize) & 255;
                let prev_sf = val_at(&self.shared_sync_flags, flag_slot, 0).wrapping_add(1);
                set_val_at(&mut self.shared_sync_flags, flag_slot, prev_sf);
            }
            if matches!(
                b.opcode,
                crate::compiler::TpuOpCode::AllReduceSumF32
                    | crate::compiler::TpuOpCode::AllGather
                    | crate::compiler::TpuOpCode::ReduceScatter
                    | crate::compiler::TpuOpCode::CollectivePermute
                    | crate::compiler::TpuOpCode::AllToAll
                    | crate::compiler::TpuOpCode::CollectiveBroadcast
                    | crate::compiler::TpuOpCode::RaggedAllToAll
                    | crate::compiler::TpuOpCode::SemaphoreSignal
                    | crate::compiler::TpuOpCode::SemaphoreWait
            ) {
                let sem_idx = idx & 63;
                let prev_sem = val_at(&self.ici_semaphores, sem_idx, 0).wrapping_add(2);
                set_val_at(&mut self.ici_semaphores, sem_idx, prev_sem);
            }
        }
        total_sparse_lookups
    }

    /// Executes `program` across dual `TensorCore` (`tc_0`, `tc_1`) and 4 `SparseCore` (`SC0..SC3`)
    /// subcores, returning `(tc0_output_bytes, tc1_output_bytes, total_sparse_lookups)`.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] to execute.
    /// * `core0_inputs` - Input byte buffers for `tc_0`.
    /// * `core1_inputs` - Input byte buffers for `tc_1`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if VLIW bundle execution fails.
    pub fn execute_spmd_and_sparse_program(
        &mut self,
        program: &CompiledProgram,
        core0_inputs: &[Vec<u8>],
        core1_inputs: &[Vec<u8>],
    ) -> LibTpuResult<(Vec<u8>, Vec<u8>, u64)> {
        let total_sparse_lookups = self.record_subcore_and_ici_telemetry(program);

        let elem_type = program
            .output_shapes
            .first()
            .map_or(ElementType::F32, |s| s.element_type);
        let vec_a = self.tc_0.execute(program, core0_inputs.to_vec())?;
        let c1_inputs = if core1_inputs.is_empty() {
            core0_inputs.to_vec()
        } else {
            core1_inputs.to_vec()
        };
        let vec_b = self.tc_1.execute(program, c1_inputs)?;
        let mut res_a = vec_a.into_iter().next().unwrap_or_default();
        let mut res_b = vec_b.into_iter().next().unwrap_or_default();

        if program
            .instruction_bundles
            .iter()
            .any(|b| b.opcode == crate::compiler::TpuOpCode::AllReduceSumF32)
        {
            let v0 = elem_type.unpack_to_f64_vec(&res_a);
            let v1 = elem_type.unpack_to_f64_vec(&res_b);
            let summed: Vec<f64> = v0.iter().zip(v1.iter()).map(|(&a, &b)| a + b).collect();
            let packed = elem_type.pack_from_f64_slice(&summed);
            res_a.clone_from(&packed);
            res_b = packed;
        }
        self.shared_sync_flags[0] = self.shared_sync_flags[0].wrapping_add(2);
        Ok((res_a, res_b, total_sparse_lookups))
    }
}

impl TpuCoreVmState {
    /// Applies a live-out [`crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr`] scatter-update
    /// onto `table_slab` (`Arc<crate::pjrt::AlignedTensorSlab>`) using Copy-on-Write ownership:
    ///
    /// - When `Arc::strong_count(table_slab) == 1` (donated buffer or last-use register slot),
    ///   mutates only the `K` active scatter rows **in place** via `Arc::make_mut` without cloning
    ///   the untouched `64 MiB`–`4 GiB` backing table (`returns Ok(true)`).
    /// - When `Arc::strong_count(table_slab) > 1` (aliased non-donated input), duplicates the slab
    ///   via parallel chunked `GemmWorkerPool` streaming ([`crate::pjrt::AlignedTensorSlab::clone_parallel_cow`])
    ///   and applies the radix-bucketed scatter onto the fresh slab (`returns Ok(false)`).
    ///
    /// # Arguments
    ///
    /// * `sc_attr` - Fused `SparseCore` embedding update attribute.
    /// * `elem_type` - Embedding element type (`F32` or `Bf16`).
    /// * `idx_elem_type` - Scatter row-index element type (`S32` or `S64`).
    /// * `table_slab` - Ref-counted [`crate::pjrt::AlignedTensorSlab`] updated in place or via `CoW`.
    /// * `ids_raw` - Raw little-endian scatter row indices.
    /// * `step_raw` - Raw little-endian `[K, feature_width]` update delta payload.
    /// * `reduce_op` - Scatter combiner reduction op (`Sum`, `Max`, `Min`, `Product`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any row index in `ids_raw` lies
    /// outside `0 .. sc_attr.table_rows`.
    pub fn apply_live_out_sparsecore_cow_slab(
        sc_attr: &crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr,
        elem_type: ElementType,
        idx_elem_type: ElementType,
        table_slab: &mut std::sync::Arc<crate::pjrt::AlignedTensorSlab>,
        ids_raw: &[u8],
        step_raw: &[u8],
        reduce_op: CollectiveReductionOp,
    ) -> LibTpuResult<bool> {
        let validated_ids =
            SimulatedTpuHal::decode_and_validate_sparsecore_ids(sc_attr, idx_elem_type, ids_raw)?;
        let mutated_in_place = if std::sync::Arc::strong_count(table_slab) == 1 {
            let dst_slab = std::sync::Arc::make_mut(table_slab);
            emulator::core_engine::remove_slab_token(dst_slab.as_slice());
            SimulatedTpuHal::apply_validated_sparsecore_update_in_place(
                sc_attr,
                elem_type,
                dst_slab.as_mut_slice(),
                &validated_ids,
                step_raw,
                reduce_op,
            );
            emulator::core_engine::refresh_slab_token(dst_slab.as_slice());
            true
        } else {
            let mut cow_copy = table_slab.clone_parallel_cow();
            SimulatedTpuHal::apply_validated_sparsecore_update_in_place(
                sc_attr,
                elem_type,
                cow_copy.as_mut_slice(),
                &validated_ids,
                step_raw,
                reduce_op,
            );
            emulator::core_engine::refresh_slab_token(cow_copy.as_slice());
            *table_slab = std::sync::Arc::new(cow_copy);
            false
        };
        Ok(mutated_in_place)
    }
}
