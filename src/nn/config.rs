use std::collections::BTreeMap;
use std::num::NonZeroUsize;

const META_ARCH: &str = "fairy.arch";
const ARCH_RESNET: &str = "resnet";
const ARCH_TRANSFORMER: &str = "transformer";

const META_BODY_NUM_FILTERS: &str = "fairy.body_num_filters";
const META_BODY_NUM_RES_BLOCKS: &str = "fairy.body_num_res_blocks";
const META_VALUE_HEAD_NUM_FILTERS: &str = "fairy.value_head_num_filters";
const META_VALUE_HEAD_HIDDEN_LAYER_SIZE: &str = "fairy.value_head_hidden_layer_size";
const META_POLICY_HEAD_NUM_FILTERS: &str = "fairy.policy_head_num_filters";

const RESNET_META_KEYS: [&str; 5] = [
    META_BODY_NUM_FILTERS,
    META_BODY_NUM_RES_BLOCKS,
    META_VALUE_HEAD_NUM_FILTERS,
    META_VALUE_HEAD_HIDDEN_LAYER_SIZE,
    META_POLICY_HEAD_NUM_FILTERS,
];

const META_D_MODEL: &str = "fairy.d_model";
const META_NUM_LAYERS: &str = "fairy.num_layers";
const META_NUM_HEADS: &str = "fairy.num_heads";
const META_FFN_DIM: &str = "fairy.ffn_dim";
const META_POLICY_HEAD_DIM: &str = "fairy.policy_head_dim";
const META_VALUE_HEAD_DIM: &str = "fairy.value_head_dim";

const TRANSFORMER_META_KEYS: [&str; 6] = [
    META_D_MODEL,
    META_NUM_LAYERS,
    META_NUM_HEADS,
    META_FFN_DIM,
    META_POLICY_HEAD_DIM,
    META_VALUE_HEAD_DIM,
];

fn parse_nz(metadata: &BTreeMap<String, String>, key: &str) -> Result<NonZeroUsize, String> {
    let raw = &metadata[key];
    raw.parse::<NonZeroUsize>()
        .map_err(|e| format!("invalid metadata value for {key}={raw:?}: {e}"))
}

fn parse_usize(metadata: &BTreeMap<String, String>, key: &str) -> Result<usize, String> {
    let raw = &metadata[key];
    raw.parse::<usize>()
        .map_err(|e| format!("invalid metadata value for {key}={raw:?}: {e}"))
}

fn reject_stray_keys(
    metadata: &BTreeMap<String, String>,
    arch: &str,
    forbidden: &[&str],
) -> Result<(), String> {
    let stray: Vec<&str> = forbidden
        .iter()
        .copied()
        .filter(|k| metadata.contains_key(*k))
        .collect();
    if stray.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "unexpected metadata key(s) for {arch} architecture: {}",
            stray.join(", ")
        ))
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ResNetConfig {
    pub body_num_filters: NonZeroUsize,
    pub body_num_res_blocks: usize,
    pub value_head_num_filters: NonZeroUsize,
    pub value_head_hidden_layer_size: NonZeroUsize,
    pub policy_head_num_filters: NonZeroUsize,
}

impl ResNetConfig {
    pub const DEFAULT: Self = Self {
        body_num_filters: NonZeroUsize::new(32).unwrap(),
        body_num_res_blocks: 3,
        value_head_num_filters: NonZeroUsize::new(4).unwrap(),
        value_head_hidden_layer_size: NonZeroUsize::new(64).unwrap(),
        policy_head_num_filters: NonZeroUsize::new(8).unwrap(),
    };

    fn to_metadata(self) -> Vec<(&'static str, String)> {
        vec![
            (META_ARCH, ARCH_RESNET.to_string()),
            (META_BODY_NUM_FILTERS, self.body_num_filters.to_string()),
            (
                META_BODY_NUM_RES_BLOCKS,
                self.body_num_res_blocks.to_string(),
            ),
            (
                META_VALUE_HEAD_NUM_FILTERS,
                self.value_head_num_filters.to_string(),
            ),
            (
                META_VALUE_HEAD_HIDDEN_LAYER_SIZE,
                self.value_head_hidden_layer_size.to_string(),
            ),
            (
                META_POLICY_HEAD_NUM_FILTERS,
                self.policy_head_num_filters.to_string(),
            ),
        ]
    }

    fn from_metadata(
        metadata: &BTreeMap<String, String>,
        allow_default_when_all_missing: bool,
    ) -> Result<Self, String> {
        reject_stray_keys(metadata, ARCH_RESNET, &TRANSFORMER_META_KEYS)?;
        let missing: Vec<&str> = RESNET_META_KEYS
            .into_iter()
            .filter(|k| !metadata.contains_key(*k))
            .collect();
        if allow_default_when_all_missing && missing.len() == RESNET_META_KEYS.len() {
            return Ok(Self::DEFAULT);
        }
        if !missing.is_empty() {
            return Err(format!(
                "incomplete NN architecture metadata; missing key(s): {}",
                missing.join(", ")
            ));
        }

        Ok(Self {
            body_num_filters: parse_nz(metadata, META_BODY_NUM_FILTERS)?,
            body_num_res_blocks: parse_usize(metadata, META_BODY_NUM_RES_BLOCKS)?,
            value_head_num_filters: parse_nz(metadata, META_VALUE_HEAD_NUM_FILTERS)?,
            value_head_hidden_layer_size: parse_nz(metadata, META_VALUE_HEAD_HIDDEN_LAYER_SIZE)?,
            policy_head_num_filters: parse_nz(metadata, META_POLICY_HEAD_NUM_FILTERS)?,
        })
    }
}

impl Default for ResNetConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TransformerConfig {
    d_model: NonZeroUsize,
    num_layers: NonZeroUsize,
    num_heads: NonZeroUsize,
    ffn_dim: NonZeroUsize,
    policy_head_dim: NonZeroUsize,
    value_head_dim: NonZeroUsize,
}

impl TransformerConfig {
    pub const DEFAULT: Self = Self {
        d_model: NonZeroUsize::new(128).unwrap(),
        num_layers: NonZeroUsize::new(6).unwrap(),
        num_heads: NonZeroUsize::new(4).unwrap(),
        ffn_dim: NonZeroUsize::new(384).unwrap(),
        policy_head_dim: NonZeroUsize::new(32).unwrap(),
        value_head_dim: NonZeroUsize::new(64).unwrap(),
    };

    pub fn new(
        d_model: NonZeroUsize,
        num_layers: NonZeroUsize,
        num_heads: NonZeroUsize,
        ffn_dim: NonZeroUsize,
        policy_head_dim: NonZeroUsize,
        value_head_dim: NonZeroUsize,
    ) -> Result<Self, String> {
        let d = d_model.get();
        let h = num_heads.get();
        if !d.is_multiple_of(h) {
            return Err(format!(
                "d_model ({d}) must be divisible by num_heads ({h})"
            ));
        }
        let head_dim = d / h;
        if !head_dim.is_multiple_of(2) {
            return Err(format!(
                "head_dim (d_model / num_heads = {head_dim}) must be even for 2D RoPE"
            ));
        }
        Ok(Self {
            d_model,
            num_layers,
            num_heads,
            ffn_dim,
            policy_head_dim,
            value_head_dim,
        })
    }

    pub const fn d_model(self) -> NonZeroUsize {
        self.d_model
    }

    pub const fn num_layers(self) -> NonZeroUsize {
        self.num_layers
    }

    pub const fn num_heads(self) -> NonZeroUsize {
        self.num_heads
    }

    pub const fn head_dim(self) -> NonZeroUsize {
        NonZeroUsize::new(self.d_model.get() / self.num_heads.get())
            .expect("d_model is a positive multiple of num_heads")
    }

    pub const fn ffn_dim(self) -> NonZeroUsize {
        self.ffn_dim
    }

    pub const fn policy_head_dim(self) -> NonZeroUsize {
        self.policy_head_dim
    }

    pub const fn value_head_dim(self) -> NonZeroUsize {
        self.value_head_dim
    }

    fn to_metadata(self) -> Vec<(&'static str, String)> {
        vec![
            (META_ARCH, ARCH_TRANSFORMER.to_string()),
            (META_D_MODEL, self.d_model.to_string()),
            (META_NUM_LAYERS, self.num_layers.to_string()),
            (META_NUM_HEADS, self.num_heads.to_string()),
            (META_FFN_DIM, self.ffn_dim.to_string()),
            (META_POLICY_HEAD_DIM, self.policy_head_dim.to_string()),
            (META_VALUE_HEAD_DIM, self.value_head_dim.to_string()),
        ]
    }

    fn from_metadata(metadata: &BTreeMap<String, String>) -> Result<Self, String> {
        reject_stray_keys(metadata, ARCH_TRANSFORMER, &RESNET_META_KEYS)?;
        let missing: Vec<&str> = TRANSFORMER_META_KEYS
            .into_iter()
            .filter(|k| !metadata.contains_key(*k))
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "incomplete NN architecture metadata; missing key(s): {}",
                missing.join(", ")
            ));
        }

        Self::new(
            parse_nz(metadata, META_D_MODEL)?,
            parse_nz(metadata, META_NUM_LAYERS)?,
            parse_nz(metadata, META_NUM_HEADS)?,
            parse_nz(metadata, META_FFN_DIM)?,
            parse_nz(metadata, META_POLICY_HEAD_DIM)?,
            parse_nz(metadata, META_VALUE_HEAD_DIM)?,
        )
    }
}

impl Default for TransformerConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NNConfig {
    ResNet(ResNetConfig),
    Transformer(TransformerConfig),
}

impl NNConfig {
    pub const DEFAULT: Self = Self::ResNet(ResNetConfig::DEFAULT);

    pub(crate) fn to_metadata(self) -> Vec<(&'static str, String)> {
        match self {
            Self::ResNet(cfg) => cfg.to_metadata(),
            Self::Transformer(cfg) => cfg.to_metadata(),
        }
    }

    pub(crate) fn from_metadata(metadata: &BTreeMap<String, String>) -> Result<Self, String> {
        match metadata.get(META_ARCH).map(String::as_str) {
            None => ResNetConfig::from_metadata(metadata, true).map(Self::ResNet),
            Some(ARCH_RESNET) => ResNetConfig::from_metadata(metadata, false).map(Self::ResNet),
            Some(ARCH_TRANSFORMER) => {
                TransformerConfig::from_metadata(metadata).map(Self::Transformer)
            }
            Some(other) => Err(format!("unknown NN architecture {other:?}")),
        }
    }
}

impl Default for NNConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ResNetConfigOverrides {
    pub body_num_filters: Option<NonZeroUsize>,
    pub body_num_res_blocks: Option<usize>,
    pub value_head_num_filters: Option<NonZeroUsize>,
    pub value_head_hidden_layer_size: Option<NonZeroUsize>,
    pub policy_head_num_filters: Option<NonZeroUsize>,
}

impl ResNetConfigOverrides {
    pub const fn is_empty(&self) -> bool {
        self.body_num_filters.is_none()
            && self.body_num_res_blocks.is_none()
            && self.value_head_num_filters.is_none()
            && self.value_head_hidden_layer_size.is_none()
            && self.policy_head_num_filters.is_none()
    }

    fn resolve_default(self) -> ResNetConfig {
        let d = ResNetConfig::DEFAULT;
        ResNetConfig {
            body_num_filters: self.body_num_filters.unwrap_or(d.body_num_filters),
            body_num_res_blocks: self.body_num_res_blocks.unwrap_or(d.body_num_res_blocks),
            value_head_num_filters: self
                .value_head_num_filters
                .unwrap_or(d.value_head_num_filters),
            value_head_hidden_layer_size: self
                .value_head_hidden_layer_size
                .unwrap_or(d.value_head_hidden_layer_size),
            policy_head_num_filters: self
                .policy_head_num_filters
                .unwrap_or(d.policy_head_num_filters),
        }
    }

    fn validate_matches(self, expected: ResNetConfig) -> Result<(), String> {
        let mut mismatches = Vec::new();
        let mut check = |name: &str, cli: Option<usize>, ckpt: usize| {
            if let Some(v) = cli {
                if v != ckpt {
                    mismatches.push(format!("{name}: CLI={v}, checkpoint={ckpt}"));
                }
            }
        };
        check(
            "body_num_filters",
            self.body_num_filters.map(NonZeroUsize::get),
            expected.body_num_filters.get(),
        );
        check(
            "body_num_res_blocks",
            self.body_num_res_blocks,
            expected.body_num_res_blocks,
        );
        check(
            "value_head_num_filters",
            self.value_head_num_filters.map(NonZeroUsize::get),
            expected.value_head_num_filters.get(),
        );
        check(
            "value_head_hidden_layer_size",
            self.value_head_hidden_layer_size.map(NonZeroUsize::get),
            expected.value_head_hidden_layer_size.get(),
        );
        check(
            "policy_head_num_filters",
            self.policy_head_num_filters.map(NonZeroUsize::get),
            expected.policy_head_num_filters.get(),
        );
        if mismatches.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "NN architecture CLI flags do not match checkpoint: {}",
                mismatches.join(", ")
            ))
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TransformerConfigOverrides {
    pub d_model: Option<NonZeroUsize>,
    pub num_layers: Option<NonZeroUsize>,
    pub num_heads: Option<NonZeroUsize>,
    pub ffn_dim: Option<NonZeroUsize>,
    pub policy_head_dim: Option<NonZeroUsize>,
    pub value_head_dim: Option<NonZeroUsize>,
}

impl TransformerConfigOverrides {
    pub const fn is_empty(&self) -> bool {
        self.d_model.is_none()
            && self.num_layers.is_none()
            && self.num_heads.is_none()
            && self.ffn_dim.is_none()
            && self.policy_head_dim.is_none()
            && self.value_head_dim.is_none()
    }

    fn resolve_default(self) -> Result<TransformerConfig, String> {
        let d = TransformerConfig::DEFAULT;
        TransformerConfig::new(
            self.d_model.unwrap_or(d.d_model()),
            self.num_layers.unwrap_or(d.num_layers()),
            self.num_heads.unwrap_or(d.num_heads()),
            self.ffn_dim.unwrap_or(d.ffn_dim()),
            self.policy_head_dim.unwrap_or(d.policy_head_dim()),
            self.value_head_dim.unwrap_or(d.value_head_dim()),
        )
    }

    fn validate_matches(self, expected: TransformerConfig) -> Result<(), String> {
        let mut mismatches = Vec::new();
        let mut check = |name: &str, cli: Option<NonZeroUsize>, ckpt: NonZeroUsize| {
            if let Some(v) = cli {
                if v != ckpt {
                    mismatches.push(format!("{name}: CLI={v}, checkpoint={ckpt}"));
                }
            }
        };
        check("d_model", self.d_model, expected.d_model());
        check("num_layers", self.num_layers, expected.num_layers());
        check("num_heads", self.num_heads, expected.num_heads());
        check("ffn_dim", self.ffn_dim, expected.ffn_dim());
        check(
            "policy_head_dim",
            self.policy_head_dim,
            expected.policy_head_dim(),
        );
        check(
            "value_head_dim",
            self.value_head_dim,
            expected.value_head_dim(),
        );
        if mismatches.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "NN architecture CLI flags do not match checkpoint: {}",
                mismatches.join(", ")
            ))
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum NNConfigOverrides {
    #[default]
    Unspecified,
    ResNet(ResNetConfigOverrides),
    Transformer(TransformerConfigOverrides),
}

impl NNConfigOverrides {
    pub(crate) fn resolve_default(self) -> Result<NNConfig, String> {
        match self {
            Self::Unspecified => Ok(NNConfig::DEFAULT),
            Self::ResNet(overrides) => Ok(NNConfig::ResNet(overrides.resolve_default())),
            Self::Transformer(overrides) => overrides.resolve_default().map(NNConfig::Transformer),
        }
    }

    pub(crate) fn validate_matches(self, expected: NNConfig) -> Result<(), String> {
        match (self, expected) {
            (Self::Unspecified, NNConfig::ResNet(_) | NNConfig::Transformer(_)) => Ok(()),
            (Self::ResNet(overrides), NNConfig::ResNet(ckpt)) => overrides.validate_matches(ckpt),
            (Self::Transformer(overrides), NNConfig::Transformer(ckpt)) => {
                overrides.validate_matches(ckpt)
            }
            (Self::ResNet(_), NNConfig::Transformer(_)) => Err(
                "NN architecture CLI flags do not match checkpoint: arch: CLI=resnet, checkpoint=transformer"
                    .to_string(),
            ),
            (Self::Transformer(_), NNConfig::ResNet(_)) => Err(
                "NN architecture CLI flags do not match checkpoint: arch: CLI=transformer, checkpoint=resnet"
                    .to_string(),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nz(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }

    fn map_of(entries: Vec<(&str, String)>) -> BTreeMap<String, String> {
        entries
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect()
    }

    #[test]
    fn test_transformer_config_validation() {
        let valid = TransformerConfig::new(nz(24), nz(3), nz(4), nz(48), nz(10), nz(14)).unwrap();
        assert_eq!(valid.d_model(), nz(24));
        assert_eq!(valid.num_layers(), nz(3));
        assert_eq!(valid.num_heads(), nz(4));
        assert_eq!(valid.head_dim(), nz(6));
        assert_eq!(valid.ffn_dim(), nz(48));
        assert_eq!(valid.policy_head_dim(), nz(10));
        assert_eq!(valid.value_head_dim(), nz(14));

        // d_model not divisible by num_heads.
        for (d_model, num_heads) in [(10, 4), (15, 2), (7, 3)] {
            let err =
                TransformerConfig::new(nz(d_model), nz(1), nz(num_heads), nz(16), nz(8), nz(8))
                    .unwrap_err();
            assert!(
                err.contains("divisible"),
                "expected divisibility error for d_model={d_model}, num_heads={num_heads}: {err}"
            );
        }

        // Odd head_dim (d_model / num_heads is odd).
        for (d_model, num_heads) in [(12, 4), (6, 2), (10, 2), (3, 1)] {
            let err =
                TransformerConfig::new(nz(d_model), nz(1), nz(num_heads), nz(16), nz(8), nz(8))
                    .unwrap_err();
            assert!(
                err.contains("even"),
                "expected even head_dim error for d_model={d_model}, num_heads={num_heads}: {err}"
            );
        }
    }

    #[test]
    fn test_nn_config_metadata_codec() {
        // Empty or Burn-only metadata falls back to legacy default ResNet (3x32).
        assert_eq!(
            NNConfig::from_metadata(&BTreeMap::new()),
            Ok(NNConfig::DEFAULT)
        );
        let burn_only = BTreeMap::from([
            ("format".to_string(), "burnpack".to_string()),
            ("producer".to_string(), "burn".to_string()),
            ("version".to_string(), "0.22.1".to_string()),
        ]);
        assert_eq!(NNConfig::from_metadata(&burn_only), Ok(NNConfig::DEFAULT));

        // Round-trip for ResNet (including 0 res blocks) and Transformer configs.
        let configs = [
            NNConfig::DEFAULT,
            NNConfig::ResNet(ResNetConfig {
                body_num_filters: nz(16),
                body_num_res_blocks: 0,
                value_head_num_filters: nz(2),
                value_head_hidden_layer_size: nz(19),
                policy_head_num_filters: nz(5),
            }),
            NNConfig::ResNet(ResNetConfig {
                body_num_filters: nz(64),
                body_num_res_blocks: 7,
                value_head_num_filters: nz(6),
                value_head_hidden_layer_size: nz(96),
                policy_head_num_filters: nz(12),
            }),
            NNConfig::Transformer(TransformerConfig::DEFAULT),
            NNConfig::Transformer(
                TransformerConfig::new(nz(24), nz(2), nz(3), nz(40), nz(11), nz(17)).unwrap(),
            ),
        ];
        for config in configs {
            let mut map = burn_only.clone();
            for (k, v) in config.to_metadata() {
                map.insert(k.to_string(), v);
            }
            assert_eq!(NNConfig::from_metadata(&map), Ok(config));

            // Legacy ResNet checkpoints without fairy.arch still load when all 5 keys are present.
            if matches!(config, NNConfig::ResNet(_)) {
                map.remove(META_ARCH);
                assert_eq!(NNConfig::from_metadata(&map), Ok(config));
            }
        }

        // Explicit fairy.arch=resnet with missing keys must NOT fall back to default.
        let arch_only_resnet = BTreeMap::from([(META_ARCH.to_string(), ARCH_RESNET.to_string())]);
        let err = NNConfig::from_metadata(&arch_only_resnet).unwrap_err();
        assert!(err.contains("missing key"), "unexpected error: {err}");

        // Unknown fairy.arch fails closed.
        let unknown_arch = BTreeMap::from([(META_ARCH.to_string(), "mlp".to_string())]);
        let err = NNConfig::from_metadata(&unknown_arch).unwrap_err();
        assert!(err.contains("unknown NN architecture"), "{err}");

        // Partial ResNet metadata (with and without fairy.arch) is rejected and lists missing keys.
        let resnet_full = map_of(NNConfig::DEFAULT.to_metadata());
        for drop_arch in [false, true] {
            for missing_key in RESNET_META_KEYS {
                let mut partial = resnet_full.clone();
                if drop_arch {
                    partial.remove(META_ARCH);
                }
                partial.remove(missing_key);
                let err = NNConfig::from_metadata(&partial).unwrap_err();
                assert!(
                    err.contains(missing_key),
                    "expected missing key {missing_key} in error: {err}"
                );
            }
        }

        // Partial Transformer metadata is rejected and lists missing keys.
        let tf_full = map_of(NNConfig::Transformer(TransformerConfig::DEFAULT).to_metadata());
        for missing_key in TRANSFORMER_META_KEYS {
            let mut partial = tf_full.clone();
            partial.remove(missing_key);
            let err = NNConfig::from_metadata(&partial).unwrap_err();
            assert!(
                err.contains(missing_key),
                "expected missing key {missing_key} in error: {err}"
            );
        }

        // Stray keys across architectures are rejected (including when fairy.arch is absent).
        for stray_key in TRANSFORMER_META_KEYS {
            let mut bad_legacy = burn_only.clone();
            bad_legacy.insert(stray_key.to_string(), "8".to_string());
            let err = NNConfig::from_metadata(&bad_legacy).unwrap_err();
            assert!(err.contains(stray_key), "legacy stray {stray_key}: {err}");

            let mut bad_resnet = resnet_full.clone();
            bad_resnet.insert(stray_key.to_string(), "8".to_string());
            let err = NNConfig::from_metadata(&bad_resnet).unwrap_err();
            assert!(err.contains(stray_key), "resnet stray {stray_key}: {err}");
        }
        for stray_key in RESNET_META_KEYS {
            let mut bad_tf = tf_full.clone();
            bad_tf.insert(stray_key.to_string(), "8".to_string());
            let err = NNConfig::from_metadata(&bad_tf).unwrap_err();
            assert!(
                err.contains(stray_key),
                "transformer stray {stray_key}: {err}"
            );
        }

        // Invalid numeric values are rejected for both ResNet and Transformer keys.
        for positive_key in [
            META_BODY_NUM_FILTERS,
            META_VALUE_HEAD_NUM_FILTERS,
            META_VALUE_HEAD_HIDDEN_LAYER_SIZE,
            META_POLICY_HEAD_NUM_FILTERS,
        ] {
            for bad in ["0", "-1", "abc"] {
                let mut invalid = resnet_full.clone();
                invalid.insert(positive_key.to_string(), bad.to_string());
                let err = NNConfig::from_metadata(&invalid).unwrap_err();
                assert!(err.contains(positive_key) && err.contains(bad), "{err}");
            }
        }
        for bad in ["-1", "three"] {
            let mut invalid = resnet_full.clone();
            invalid.insert(META_BODY_NUM_RES_BLOCKS.to_string(), bad.to_string());
            let err = NNConfig::from_metadata(&invalid).unwrap_err();
            assert!(
                err.contains(META_BODY_NUM_RES_BLOCKS) && err.contains(bad),
                "{err}"
            );
        }
        for tf_key in TRANSFORMER_META_KEYS {
            for bad in ["0", "-1", "abc"] {
                let mut invalid = tf_full.clone();
                invalid.insert(tf_key.to_string(), bad.to_string());
                let err = NNConfig::from_metadata(&invalid).unwrap_err();
                assert!(err.contains(tf_key) && err.contains(bad), "{err}");
            }
        }

        // Transformer metadata with invalid d_model / num_heads fails validation.
        let mut odd_head = tf_full.clone();
        odd_head.insert(META_D_MODEL.to_string(), "12".to_string());
        odd_head.insert(META_NUM_HEADS.to_string(), "4".to_string());
        let err = NNConfig::from_metadata(&odd_head).unwrap_err();
        assert!(err.contains("even"), "{err}");
    }

    #[test]
    fn test_nn_config_overrides() {
        assert_eq!(
            NNConfigOverrides::default().resolve_default(),
            Ok(NNConfig::DEFAULT)
        );
        assert_eq!(
            NNConfigOverrides::ResNet(ResNetConfigOverrides::default()).resolve_default(),
            Ok(NNConfig::DEFAULT)
        );
        assert_eq!(
            NNConfigOverrides::Transformer(TransformerConfigOverrides::default()).resolve_default(),
            Ok(NNConfig::Transformer(TransformerConfig::DEFAULT))
        );

        let resnet_full = ResNetConfigOverrides {
            body_num_filters: Some(nz(12)),
            body_num_res_blocks: Some(5),
            value_head_num_filters: Some(nz(3)),
            value_head_hidden_layer_size: Some(nz(20)),
            policy_head_num_filters: Some(nz(6)),
        };
        let expected_resnet = NNConfig::ResNet(ResNetConfig {
            body_num_filters: nz(12),
            body_num_res_blocks: 5,
            value_head_num_filters: nz(3),
            value_head_hidden_layer_size: nz(20),
            policy_head_num_filters: nz(6),
        });
        assert_eq!(
            NNConfigOverrides::ResNet(resnet_full).resolve_default(),
            Ok(expected_resnet)
        );

        let tf_full = TransformerConfigOverrides {
            d_model: Some(nz(24)),
            num_layers: Some(nz(2)),
            num_heads: Some(nz(4)),
            ffn_dim: Some(nz(48)),
            policy_head_dim: Some(nz(10)),
            value_head_dim: Some(nz(14)),
        };
        let expected_tf = NNConfig::Transformer(
            TransformerConfig::new(nz(24), nz(2), nz(4), nz(48), nz(10), nz(14)).unwrap(),
        );
        assert_eq!(
            NNConfigOverrides::Transformer(tf_full).resolve_default(),
            Ok(expected_tf)
        );

        // Invalid Transformer overrides fail in resolve_default.
        assert!(
            NNConfigOverrides::Transformer(TransformerConfigOverrides {
                d_model: Some(nz(12)),
                num_heads: Some(nz(4)),
                ..TransformerConfigOverrides::default()
            })
            .resolve_default()
            .is_err()
        );

        // Unspecified matches both architectures.
        assert_eq!(
            NNConfigOverrides::Unspecified.validate_matches(expected_resnet),
            Ok(())
        );
        assert_eq!(
            NNConfigOverrides::Unspecified.validate_matches(expected_tf),
            Ok(())
        );
        assert_eq!(
            NNConfigOverrides::ResNet(resnet_full).validate_matches(expected_resnet),
            Ok(())
        );
        assert_eq!(
            NNConfigOverrides::Transformer(tf_full).validate_matches(expected_tf),
            Ok(())
        );

        // Cross-architecture mismatch fails closed.
        let err = NNConfigOverrides::ResNet(ResNetConfigOverrides::default())
            .validate_matches(expected_tf)
            .unwrap_err();
        assert!(
            err.contains("arch: CLI=resnet, checkpoint=transformer"),
            "{err}"
        );
        let err = NNConfigOverrides::Transformer(TransformerConfigOverrides::default())
            .validate_matches(expected_resnet)
            .unwrap_err();
        assert!(
            err.contains("arch: CLI=transformer, checkpoint=resnet"),
            "{err}"
        );

        // Per-field mismatch reporting for both architectures.
        let err = NNConfigOverrides::ResNet(resnet_full)
            .validate_matches(NNConfig::DEFAULT)
            .unwrap_err();
        for expected_part in [
            "body_num_filters: CLI=12, checkpoint=32",
            "body_num_res_blocks: CLI=5, checkpoint=3",
            "value_head_num_filters: CLI=3, checkpoint=4",
            "value_head_hidden_layer_size: CLI=20, checkpoint=64",
            "policy_head_num_filters: CLI=6, checkpoint=8",
        ] {
            assert!(err.contains(expected_part), "{err}");
        }

        let err = NNConfigOverrides::Transformer(tf_full)
            .validate_matches(NNConfig::Transformer(TransformerConfig::DEFAULT))
            .unwrap_err();
        for expected_part in [
            "d_model: CLI=24, checkpoint=128",
            "num_layers: CLI=2, checkpoint=6",
            "num_heads: CLI=4, checkpoint=4",
            "ffn_dim: CLI=48, checkpoint=384",
            "policy_head_dim: CLI=10, checkpoint=32",
            "value_head_dim: CLI=14, checkpoint=64",
        ] {
            if expected_part.contains("num_heads") {
                assert!(!err.contains("num_heads"), "{err}");
            } else {
                assert!(err.contains(expected_part), "{err}");
            }
        }
    }
}
