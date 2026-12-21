use crate::nn::{NNConfig, NNConfigOverrides, PolicyValueNet};
use burn::store::{BurnpackStore, ModuleSnapshot};
use burn::tensor::Device;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

fn resolve_burnpack_path(path: &Path) -> PathBuf {
    if path.extension().is_some() {
        return path.to_path_buf();
    }
    let mut resolved = path.to_path_buf();
    resolved.set_extension(burn::store::burn_pack::EXTENSION);
    resolved
}

fn read_model_config(resolved_path: &Path) -> Result<NNConfig, String> {
    let reader = burn::store::burn_pack::Reader::from_file_exact(resolved_path)
        .map_err(|err| format!("failed to read {}: {err}", resolved_path.display()))?;
    NNConfig::from_metadata(reader.metadata()).map_err(|err| {
        format!(
            "invalid model metadata in {}: {err}",
            resolved_path.display()
        )
    })
}

pub(super) fn save_model(model: &PolicyValueNet, p: impl AsRef<Path>) {
    let mut store = BurnpackStore::from_file(p.as_ref()).overwrite(true);
    for (key, value) in model.config().to_metadata() {
        store = store.metadata(key, value);
    }
    model.save_into(&mut store).unwrap();
}

fn load_tensors_into(model: &mut PolicyValueNet, resolved_path: &Path) -> Result<(), String> {
    let mut store = BurnpackStore::from_file(resolved_path).auto_extension(false);
    let result = model
        .load_from(&mut store)
        .map_err(|err| format!("{err}"))?;
    if !result.unused.is_empty() {
        return Err(format!(
            "checkpoint contains unexpected unused tensors: {}",
            result.unused.join(", ")
        ));
    }
    Ok(())
}

pub(super) fn try_load_model_into(
    model: &mut PolicyValueNet,
    p: impl AsRef<Path>,
) -> Result<(), String> {
    let resolved = resolve_burnpack_path(p.as_ref());
    let file_config = read_model_config(&resolved)?;
    let model_config = model.config();
    if file_config != model_config {
        return Err(format!(
            "checkpoint NN config {:?} in {} does not match model config {:?}",
            file_config,
            resolved.display(),
            model_config
        ));
    }
    load_tensors_into(model, &resolved)
        .map_err(|err| format!("failed to load model from {}: {err}", resolved.display()))
}

pub(super) fn try_load_model<const W: usize, const H: usize>(
    p: impl AsRef<Path>,
    num_moves: usize,
    device: &Device,
) -> Result<PolicyValueNet, String> {
    let resolved = resolve_burnpack_path(p.as_ref());
    let config = read_model_config(&resolved)?;
    let mut model = PolicyValueNet::new(W, H, num_moves, config, device);
    load_tensors_into(&mut model, &resolved)
        .map_err(|err| format!("failed to load model from {}: {err}", resolved.display()))?;
    Ok(model)
}

pub(super) fn load_model<const W: usize, const H: usize>(
    p: impl AsRef<Path>,
    num_moves: usize,
    device: &Device,
) -> PolicyValueNet {
    try_load_model::<W, H>(p, num_moves, device).unwrap_or_else(|err| panic!("{err}"))
}

pub(super) fn resolve_train_nn_config(
    load_vars_path: Option<&Path>,
    overrides: NNConfigOverrides,
) -> Result<NNConfig, String> {
    match load_vars_path {
        None => Ok(overrides.resolve_default()),
        Some(path) => {
            let ckpt = read_model_config(&resolve_burnpack_path(path))?;
            overrides.validate_matches(ckpt)?;
            Ok(ckpt)
        }
    }
}

pub(super) fn checkpoint_path(base: &Path, epoch: usize) -> PathBuf {
    let stem = base
        .file_stem()
        .expect("save_vars_path must have a file name");
    let mut name = OsString::from(stem);
    name.push(format!("_epoch_{epoch}"));
    if let Some(ext) = base.extension() {
        name.push(".");
        name.push(ext);
    }
    base.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Board, BoardSquare, presets};
    use crate::coord::Coord;
    use crate::moves;
    use crate::nn::{ComputeDevice, boards_to_tensor};
    use crate::nn_ai::game::{BoardState, GameState, all_possible_moves_idx};
    use crate::nn_ai::mcts::{MctsSearch, NnPlayer, SearchConfig};
    use crate::nn_ai::test_support::{TempFileGuard, TestSearch, nz, save_raw_model};
    use crate::piece::{Piece, Type};
    use crate::player::Player;

    #[test]
    fn test_checkpoint_path() {
        let cases = [
            ("model.bpk", 0, "model_epoch_0.bpk"),
            ("weights/model.bpk", 5, "weights/model_epoch_5.bpk"),
            ("weights/model.ckpt", 10, "weights/model_epoch_10.ckpt"),
            ("weights/model", 15, "weights/model_epoch_15"),
            ("weights/model.v1.bpk", 5, "weights/model.v1_epoch_5.bpk"),
            ("dir.v1/model.bpk", 5, "dir.v1/model_epoch_5.bpk"),
            ("dir.v1/model", 5, "dir.v1/model_epoch_5"),
            ("weights/.model", 5, "weights/.model_epoch_5"),
            ("weights/.model.bpk", 5, "weights/.model_epoch_5.bpk"),
        ];
        for (base, epoch, expected) in cases {
            assert_eq!(
                checkpoint_path(Path::new(base), epoch),
                PathBuf::from(expected),
                "base={base} epoch={epoch}"
            );
        }
    }

    #[test]
    fn test_checkpoint_save_load_round_trip() {
        let state = BoardState {
            board: BoardSquare::<2, 2>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(1, 1), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let ts1 = TestSearch::<2, 2>::new();
        let (v1, p1) = ts1.search().value_and_policy(&state).unwrap();

        let base_bpk = TempFileGuard::new_bpk("checkpoint_round_trip");
        let base_no_ext = base_bpk.0.with_extension("");

        for (base, epoch) in [(base_bpk.as_ref(), 5), (base_no_ext.as_path(), 10)] {
            let ckpt = checkpoint_path(base, epoch);
            let on_disk = TempFileGuard(ckpt.with_extension("bpk"));
            let mut ts2 = TestSearch::<2, 2>::new();
            assert_ne!(ts2.search().value_and_policy(&state).unwrap().0, v1);

            save_model(&ts1.model, &ckpt);
            assert!(
                on_disk.as_ref().is_file(),
                "expected checkpoint file at {:?}",
                on_disk.as_ref()
            );

            try_load_model_into(&mut ts2.model, &ckpt).unwrap();
            let (v_loaded, p_loaded) = ts2.search().value_and_policy(&state).unwrap();
            assert_eq!(v1, v_loaded);
            assert_eq!(p1, p_loaded);
        }
    }

    #[test]
    fn test_custom_arch_save_load_and_validation() {
        let state = BoardState {
            board: BoardSquare::<3, 3>::with_pieces(&[
                (Coord::new(0, 0), Piece::new(Player::White, Type::King)),
                (Coord::new(2, 2), Piece::new(Player::Black, Type::King)),
            ]),
            player: Player::White,
        };
        let device = Device::flex();
        let moves_idx = all_possible_moves_idx(3, 3);
        let num_moves = moves_idx.len();

        let zero_block_config = NNConfig {
            body_num_filters: nz(12),
            body_num_res_blocks: 0,
            value_head_num_filters: nz(2),
            value_head_hidden_layer_size: nz(17),
            policy_head_num_filters: nz(5),
        };
        let custom_config = NNConfig {
            body_num_filters: nz(16),
            body_num_res_blocks: 2,
            value_head_num_filters: nz(3),
            value_head_hidden_layer_size: nz(24),
            policy_head_num_filters: nz(6),
        };

        // Round-trip custom architectures (including 0 res blocks and extensionless path).
        for (config, use_no_ext) in [(zero_block_config, false), (custom_config, true)] {
            let ts = TestSearch::<3, 3>::with_config(config);
            let (v_orig, p_orig) = ts.search().value_and_policy(&state).unwrap();

            let guard = TempFileGuard::new_bpk("custom_arch_round_trip");
            let save_path = if use_no_ext {
                guard.0.with_extension("")
            } else {
                guard.0.clone()
            };
            save_model(&ts.model, &save_path);

            let loaded_model = load_model::<3, 3>(&save_path, num_moves, &device);
            assert_eq!(loaded_model.config(), config);
            let search_config = SearchConfig {
                all_possible_moves_idx: &moves_idx,
                exploration_factor: 1.0,
                num_rollouts_per_state: 4,
            };
            let loaded_search = MctsSearch::<3, 3>::direct(search_config, &loaded_model, &device);
            let (v_loaded, p_loaded) = loaded_search.value_and_policy(&state).unwrap();
            assert_eq!(v_loaded, v_orig);
            assert_eq!(p_loaded, p_orig);

            // try_load_model_into succeeds for matching config and fails closed on mismatch.
            let mut matching = TestSearch::<3, 3>::with_config(config);
            assert_eq!(try_load_model_into(&mut matching.model, &save_path), Ok(()));
            assert_eq!(
                matching.search().value_and_policy(&state).unwrap(),
                (v_orig, p_orig)
            );

            let mut default_ts = TestSearch::<3, 3>::new();
            let mismatch_err = try_load_model_into(&mut default_ts.model, &save_path).unwrap_err();
            assert!(
                mismatch_err.contains("does not match model config"),
                "unexpected mismatch error: {mismatch_err}"
            );
        }

        // Pre-metadata BurnpackStore checkpoint (no fairy.* keys) loads via default 3x32 fallback.
        let default_ts = TestSearch::<3, 3>::new();
        let (v_def, p_def) = default_ts.search().value_and_policy(&state).unwrap();
        let raw_default_guard = TempFileGuard::new_bpk("pre_metadata_default");
        save_raw_model(&default_ts.model, &raw_default_guard);
        assert_eq!(
            read_model_config(raw_default_guard.as_ref()),
            Ok(NNConfig::DEFAULT)
        );
        let loaded_default = load_model::<3, 3>(&raw_default_guard, num_moves, &device);
        assert_eq!(loaded_default.config(), NNConfig::DEFAULT);
        let loaded_default_search = MctsSearch::<3, 3>::direct(
            SearchConfig {
                all_possible_moves_idx: &moves_idx,
                exploration_factor: 1.0,
                num_rollouts_per_state: 4,
            },
            &loaded_default,
            &device,
        );
        assert_eq!(
            loaded_default_search.value_and_policy(&state),
            Ok((v_def, p_def))
        );

        // Raw .bpk with extra res blocks (no metadata -> falls back to 3 blocks) is rejected by
        // load_tensors_into because res_blocks 3..5 remain unused instead of being silently dropped.
        let deeper_config = NNConfig {
            body_num_res_blocks: 5,
            ..NNConfig::DEFAULT
        };
        let deeper_model = PolicyValueNet::new(3, 3, num_moves, deeper_config, &device);
        let extra_tensors_guard = TempFileGuard::new_bpk("extra_unused_tensors");
        save_raw_model(&deeper_model, &extra_tensors_guard);
        let mut target_default = PolicyValueNet::new(3, 3, num_moves, NNConfig::DEFAULT, &device);
        let unused_err =
            load_tensors_into(&mut target_default, extra_tensors_guard.as_ref()).unwrap_err();
        assert!(
            unused_err.contains("unused tensors"),
            "expected unused tensors error, got: {unused_err}"
        );
    }

    #[test]
    fn test_resolve_train_nn_config() {
        let device = Device::flex();

        // None -> resolves defaults + overrides.
        assert_eq!(
            resolve_train_nn_config(None, NNConfigOverrides::default()),
            Ok(NNConfig::DEFAULT)
        );
        let custom_overrides = NNConfigOverrides {
            body_num_filters: Some(nz(16)),
            body_num_res_blocks: Some(1),
            value_head_num_filters: Some(nz(2)),
            value_head_hidden_layer_size: Some(nz(18)),
            policy_head_num_filters: Some(nz(4)),
        };
        let custom_config = custom_overrides.resolve_default();
        assert_eq!(
            resolve_train_nn_config(None, custom_overrides),
            Ok(custom_config)
        );

        // Some(custom checkpoint): empty and matching overrides succeed, conflicting fails.
        let custom_guard = TempFileGuard::new_bpk("resolve_train_custom");
        let custom_model = PolicyValueNet::new(3, 3, 10, custom_config, &device);
        save_model(&custom_model, &custom_guard);
        let custom_no_ext = custom_guard.0.with_extension("");

        for path in [custom_guard.as_ref(), custom_no_ext.as_path()] {
            assert_eq!(
                resolve_train_nn_config(Some(path), NNConfigOverrides::default()),
                Ok(custom_config)
            );
            assert_eq!(
                resolve_train_nn_config(Some(path), custom_overrides),
                Ok(custom_config)
            );
            let conflicting = NNConfigOverrides {
                body_num_filters: Some(nz(32)),
                ..NNConfigOverrides::default()
            };
            let err = resolve_train_nn_config(Some(path), conflicting).unwrap_err();
            assert!(
                err.contains("body_num_filters: CLI=32, checkpoint=16"),
                "unexpected conflict error: {err}"
            );
        }

        // Some(pre-metadata checkpoint): resolves to DEFAULT, rejects conflicting overrides.
        let pre_meta_guard = TempFileGuard::new_bpk("resolve_train_pre_meta");
        let default_model = PolicyValueNet::new(3, 3, 10, NNConfig::DEFAULT, &device);
        save_raw_model(&default_model, &pre_meta_guard);
        assert_eq!(
            resolve_train_nn_config(Some(pre_meta_guard.as_ref()), NNConfigOverrides::default()),
            Ok(NNConfig::DEFAULT)
        );
        let err = resolve_train_nn_config(
            Some(pre_meta_guard.as_ref()),
            NNConfigOverrides {
                body_num_res_blocks: Some(0),
                ..NNConfigOverrides::default()
            },
        )
        .unwrap_err();
        assert!(
            err.contains("body_num_res_blocks: CLI=0, checkpoint=3"),
            "unexpected conflict error: {err}"
        );
    }

    #[test]
    #[ignore = "requires CUDA runtime"]
    fn test_cuda_cpu_checkpoint_cross_loading() {
        let cpu_dev = ComputeDevice::Cpu.to_burn_device();
        let cuda_dev = ComputeDevice::Cuda(0).to_burn_device();
        let custom_config = NNConfig {
            body_num_filters: nz(12),
            body_num_res_blocks: 1,
            value_head_num_filters: nz(3),
            value_head_hidden_layer_size: nz(20),
            policy_head_num_filters: nz(5),
        };
        let moves_idx = all_possible_moves_idx(6, 6);
        let num_moves = moves_idx.len();

        let boards = [presets::los_alamos(), BoardSquare::<6, 6>::default()];
        let inputs = [(&boards[0], Player::White), (&boards[1], Player::Black)];
        let xs_cpu = boards_to_tensor(inputs, &cpu_dev);
        let xs_cuda = boards_to_tensor(inputs, &cuda_dev);

        // Save a custom-config model on CPU.
        let cpu_model = PolicyValueNet::new(6, 6, num_moves, custom_config, &cpu_dev);
        let (cpu_ps, cpu_vs) = cpu_model.forward(xs_cpu.clone());
        let cpu_ps = cpu_ps.into_data().try_to_vec::<f32>().unwrap();
        let cpu_vs = cpu_vs.into_data().try_to_vec::<f32>().unwrap();

        let cpu_ckpt = TempFileGuard::new_bpk("cross_load_cpu_to_cuda");
        save_model(&cpu_model, &cpu_ckpt);

        // Direction 1: CPU -> CUDA via try_load_model, NnPlayer::load, and try_load_model_into.
        let cuda_model = try_load_model::<6, 6>(&cpu_ckpt, num_moves, &cuda_dev).unwrap();
        assert_eq!(cuda_model.config(), custom_config);
        let (cuda_ps, cuda_vs) = cuda_model.forward(xs_cuda);
        let cuda_ps = cuda_ps.into_data().try_to_vec::<f32>().unwrap();
        let cuda_vs = cuda_vs.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(cpu_ps.len(), cuda_ps.len());
        assert_eq!(cpu_vs.len(), cuda_vs.len());
        for (i, (a, b)) in cpu_ps.iter().zip(&cuda_ps).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-4,
                "CPU->CUDA policy mismatch at {i}: cpu={a}, cuda={b}"
            );
        }
        for (i, (a, b)) in cpu_vs.iter().zip(&cuda_vs).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-4,
                "CPU->CUDA value mismatch at {i}: cpu={a}, cuda={b}"
            );
        }

        let cuda_player =
            NnPlayer::<6, 6>::load(&cpu_ckpt, nz(2), 1.0, ComputeDevice::Cuda(0)).unwrap();
        assert_eq!(cuda_player.config(), custom_config);
        let mut game = GameState::new(presets::los_alamos(), Player::White);
        let nn_move = cuda_player.select_move(&mut game).unwrap();
        assert_eq!(nn_move.total_visits, 2);
        assert!(moves::all_legal_moves(game.board(), Player::White).contains(&nn_move.mv));

        let mut cuda_train_model =
            PolicyValueNet::new(6, 6, num_moves, custom_config, &cuda_dev.clone().autodiff());
        try_load_model_into(&mut cuda_train_model, &cpu_ckpt).unwrap();

        // Direction 2: CUDA -> CPU.
        let cuda_ckpt = TempFileGuard::new_bpk("cross_load_cuda_to_cpu");
        save_model(&cuda_model, &cuda_ckpt);

        let reloaded_cpu = try_load_model::<6, 6>(&cuda_ckpt, num_moves, &cpu_dev).unwrap();
        assert_eq!(reloaded_cpu.config(), custom_config);
        let (reloaded_ps, reloaded_vs) = reloaded_cpu.forward(xs_cpu);
        let reloaded_ps = reloaded_ps.into_data().try_to_vec::<f32>().unwrap();
        let reloaded_vs = reloaded_vs.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(cpu_ps.len(), reloaded_ps.len());
        assert_eq!(cpu_vs.len(), reloaded_vs.len());
        for (i, (a, b)) in cpu_ps.iter().zip(&reloaded_ps).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "CUDA->CPU policy mismatch at {i}: orig={a}, reloaded={b}"
            );
        }
        for (i, (a, b)) in cpu_vs.iter().zip(&reloaded_vs).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "CUDA->CPU value mismatch at {i}: orig={a}, reloaded={b}"
            );
        }

        let cpu_player =
            NnPlayer::<6, 6>::load(&cuda_ckpt, nz(2), 1.0, ComputeDevice::Cpu).unwrap();
        assert_eq!(cpu_player.config(), custom_config);
    }
}
