use crate::nn::{NNConfig, NNConfigOverrides, PolicyValueNet};
use burn::store::BurnpackStore;
use burn::tensor::{DType, Device};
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
    assert_eq!(
        model.dtype(),
        DType::F32,
        "checkpoints must be saved in F32, got {:?}",
        model.dtype()
    );
    let mut store = BurnpackStore::from_file(p.as_ref()).overwrite(true);
    for (key, value) in model.config().to_metadata() {
        store = store.metadata(key, value);
    }
    model.save_into_store(&mut store).unwrap();
}

fn load_tensors_into(model: &mut PolicyValueNet, resolved_path: &Path) -> Result<(), String> {
    let mut store = BurnpackStore::from_file(resolved_path).auto_extension(false);
    let result = model
        .load_from_store(&mut store)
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
        None => overrides.resolve_default(),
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
    use crate::board::{Board, BoardSquare};
    use crate::coord::Coord;
    use crate::nn::{
        ResNetConfig, ResNetConfigOverrides, TransformerConfig, TransformerConfigOverrides,
    };
    use crate::nn_ai::game::{BoardState, all_possible_moves_idx};
    use crate::nn_ai::mcts::{MctsSearch, SearchConfig};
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

        let zero_block_config = NNConfig::ResNet(ResNetConfig {
            body_num_filters: nz(12),
            body_num_res_blocks: 0,
            value_head_num_filters: nz(2),
            value_head_hidden_layer_size: nz(17),
            policy_head_num_filters: nz(5),
        });
        let custom_config = NNConfig::ResNet(ResNetConfig {
            body_num_filters: nz(16),
            body_num_res_blocks: 2,
            value_head_num_filters: nz(3),
            value_head_hidden_layer_size: nz(24),
            policy_head_num_filters: nz(6),
        });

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
            assert_ne!(
                matching.search().value_and_policy(&state).unwrap().0,
                v_orig
            );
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
        let deeper_config = NNConfig::ResNet(ResNetConfig {
            body_num_res_blocks: 5,
            ..ResNetConfig::DEFAULT
        });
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
        let custom_overrides = NNConfigOverrides::ResNet(ResNetConfigOverrides {
            body_num_filters: Some(nz(16)),
            body_num_res_blocks: Some(1),
            value_head_num_filters: Some(nz(2)),
            value_head_hidden_layer_size: Some(nz(18)),
            policy_head_num_filters: Some(nz(4)),
        });
        let custom_config = custom_overrides.resolve_default().unwrap();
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
            let conflicting = NNConfigOverrides::ResNet(ResNetConfigOverrides {
                body_num_filters: Some(nz(32)),
                ..ResNetConfigOverrides::default()
            });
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
            NNConfigOverrides::ResNet(ResNetConfigOverrides {
                body_num_res_blocks: Some(0),
                ..ResNetConfigOverrides::default()
            }),
        )
        .unwrap_err();
        assert!(
            err.contains("body_num_res_blocks: CLI=0, checkpoint=3"),
            "unexpected conflict error: {err}"
        );
    }

    #[test]
    fn test_save_model_rejects_bf16() {
        let device = Device::flex();
        let fp32 = PolicyValueNet::new(2, 2, 4, NNConfig::DEFAULT, &device);
        let bf16 = fp32.to_inference(burn::tensor::FloatDType::BF16);
        let guard = TempFileGuard::new_bpk("save_model_rejects_bf16");

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            save_model(&bf16, &guard);
        }));
        assert!(res.is_err(), "expected save_model to reject BF16 model");
        assert!(
            !guard.as_ref().exists(),
            "BF16 save must fail before writing checkpoint file"
        );
    }

    #[test]
    fn test_transformer_checkpoint_round_trip_and_cross_arch_rejection() {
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

        let tf_cfg = NNConfig::Transformer(
            TransformerConfig::new(nz(16), nz(2), nz(4), nz(24), nz(8), nz(12)).unwrap(),
        );
        let other_tf_cfg = NNConfig::Transformer(
            TransformerConfig::new(nz(12), nz(1), nz(3), nz(16), nz(6), nz(10)).unwrap(),
        );

        let ts = TestSearch::<3, 3>::with_config(tf_cfg);
        let (v_orig, p_orig) = ts.search().value_and_policy(&state).unwrap();

        let tf_guard = TempFileGuard::new_bpk("transformer_round_trip");
        let tf_no_ext = tf_guard.0.with_extension("");
        save_model(&ts.model, &tf_guard);

        for path in [tf_guard.as_ref(), tf_no_ext.as_path()] {
            let loaded = load_model::<3, 3>(path, num_moves, &device);
            assert_eq!(loaded.config(), tf_cfg);
            let search = MctsSearch::<3, 3>::direct(
                SearchConfig {
                    all_possible_moves_idx: &moves_idx,
                    exploration_factor: 1.0,
                    num_rollouts_per_state: 4,
                },
                &loaded,
                &device,
            );
            let (v_loaded, p_loaded) = search.value_and_policy(&state).unwrap();
            assert_eq!(v_loaded, v_orig);
            assert_eq!(p_loaded, p_orig);

            // Matching Transformer target succeeds; mismatched Transformer or ResNet fails closed.
            let mut matching = TestSearch::<3, 3>::with_config(tf_cfg);
            assert_eq!(try_load_model_into(&mut matching.model, path), Ok(()));
            let (v_match, p_match) = matching.search().value_and_policy(&state).unwrap();
            assert_eq!(v_match, v_orig);
            assert_eq!(p_match, p_orig);

            for wrong_cfg in [other_tf_cfg, NNConfig::DEFAULT] {
                let mut wrong = TestSearch::<3, 3>::with_config(wrong_cfg);
                let err = try_load_model_into(&mut wrong.model, path).unwrap_err();
                assert!(err.contains("does not match model config"), "{err}");
            }

            // resolve_train_nn_config accepts Unspecified and matching Transformer overrides,
            // and rejects conflicting Transformer overrides or ResNet overrides.
            assert_eq!(
                resolve_train_nn_config(Some(path), NNConfigOverrides::Unspecified),
                Ok(tf_cfg)
            );
            assert_eq!(
                resolve_train_nn_config(
                    Some(path),
                    NNConfigOverrides::Transformer(TransformerConfigOverrides {
                        d_model: Some(nz(16)),
                        num_layers: Some(nz(2)),
                        ..TransformerConfigOverrides::default()
                    }),
                ),
                Ok(tf_cfg)
            );
            let err = resolve_train_nn_config(
                Some(path),
                NNConfigOverrides::Transformer(TransformerConfigOverrides {
                    d_model: Some(nz(32)),
                    ..TransformerConfigOverrides::default()
                }),
            )
            .unwrap_err();
            assert!(err.contains("d_model: CLI=32, checkpoint=16"), "{err}");

            let cross_err = resolve_train_nn_config(
                Some(path),
                NNConfigOverrides::ResNet(ResNetConfigOverrides::default()),
            )
            .unwrap_err();
            assert!(
                cross_err.contains("arch: CLI=resnet, checkpoint=transformer"),
                "{cross_err}"
            );
        }

        // Cross-arch rejection in reverse: Transformer overrides against a ResNet checkpoint.
        let resnet_guard = TempFileGuard::new_bpk("resnet_for_cross_arch");
        let resnet_ts = TestSearch::<3, 3>::new();
        save_model(&resnet_ts.model, &resnet_guard);
        let err = resolve_train_nn_config(
            Some(resnet_guard.as_ref()),
            NNConfigOverrides::Transformer(TransformerConfigOverrides::default()),
        )
        .unwrap_err();
        assert!(
            err.contains("arch: CLI=transformer, checkpoint=resnet"),
            "{err}"
        );

        // BF16 Transformer save must fail before creating the checkpoint file.
        let bf16_tf = ts.model.to_inference(burn::tensor::FloatDType::BF16);
        let bf16_guard = TempFileGuard::new_bpk("transformer_bf16_reject");
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                save_model(&bf16_tf, &bf16_guard);
            }))
            .is_err()
        );
        assert!(!bf16_guard.as_ref().exists());
    }
}
