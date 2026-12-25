use std::collections::BTreeMap;
use std::num::NonZeroUsize;

const META_BODY_NUM_FILTERS: &str = "fairy.body_num_filters";
const META_BODY_NUM_RES_BLOCKS: &str = "fairy.body_num_res_blocks";
const META_VALUE_HEAD_NUM_FILTERS: &str = "fairy.value_head_num_filters";
const META_VALUE_HEAD_HIDDEN_LAYER_SIZE: &str = "fairy.value_head_hidden_layer_size";
const META_POLICY_HEAD_NUM_FILTERS: &str = "fairy.policy_head_num_filters";

const ALL_META_KEYS: [&str; 5] = [
    META_BODY_NUM_FILTERS,
    META_BODY_NUM_RES_BLOCKS,
    META_VALUE_HEAD_NUM_FILTERS,
    META_VALUE_HEAD_HIDDEN_LAYER_SIZE,
    META_POLICY_HEAD_NUM_FILTERS,
];

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct NNConfig {
    pub body_num_filters: NonZeroUsize,
    pub body_num_res_blocks: usize,
    pub value_head_num_filters: NonZeroUsize,
    pub value_head_hidden_layer_size: NonZeroUsize,
    pub policy_head_num_filters: NonZeroUsize,
}

impl NNConfig {
    pub const DEFAULT: Self = Self {
        body_num_filters: NonZeroUsize::new(32).unwrap(),
        body_num_res_blocks: 3,
        value_head_num_filters: NonZeroUsize::new(4).unwrap(),
        value_head_hidden_layer_size: NonZeroUsize::new(64).unwrap(),
        policy_head_num_filters: NonZeroUsize::new(8).unwrap(),
    };

    pub(crate) fn to_metadata(self) -> [(&'static str, String); 5] {
        [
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

    pub(crate) fn from_metadata(metadata: &BTreeMap<String, String>) -> Result<Self, String> {
        let missing: Vec<&str> = ALL_META_KEYS
            .into_iter()
            .filter(|k| !metadata.contains_key(*k))
            .collect();
        if missing.len() == ALL_META_KEYS.len() {
            return Ok(Self::DEFAULT);
        }
        if !missing.is_empty() {
            return Err(format!(
                "incomplete NN architecture metadata; missing key(s): {}",
                missing.join(", ")
            ));
        }

        let parse_nz = |key: &str| -> Result<NonZeroUsize, String> {
            let raw = &metadata[key];
            raw.parse::<NonZeroUsize>()
                .map_err(|e| format!("invalid metadata value for {key}={raw:?}: {e}"))
        };
        let parse_usize = |key: &str| -> Result<usize, String> {
            let raw = &metadata[key];
            raw.parse::<usize>()
                .map_err(|e| format!("invalid metadata value for {key}={raw:?}: {e}"))
        };

        Ok(Self {
            body_num_filters: parse_nz(META_BODY_NUM_FILTERS)?,
            body_num_res_blocks: parse_usize(META_BODY_NUM_RES_BLOCKS)?,
            value_head_num_filters: parse_nz(META_VALUE_HEAD_NUM_FILTERS)?,
            value_head_hidden_layer_size: parse_nz(META_VALUE_HEAD_HIDDEN_LAYER_SIZE)?,
            policy_head_num_filters: parse_nz(META_POLICY_HEAD_NUM_FILTERS)?,
        })
    }
}

impl Default for NNConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct NNConfigOverrides {
    pub body_num_filters: Option<NonZeroUsize>,
    pub body_num_res_blocks: Option<usize>,
    pub value_head_num_filters: Option<NonZeroUsize>,
    pub value_head_hidden_layer_size: Option<NonZeroUsize>,
    pub policy_head_num_filters: Option<NonZeroUsize>,
}

impl NNConfigOverrides {
    pub(crate) fn resolve_default(self) -> NNConfig {
        let d = NNConfig::DEFAULT;
        NNConfig {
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

    pub(crate) fn validate_matches(self, expected: NNConfig) -> Result<(), String> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn nz(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }

    #[test]
    fn test_nn_config_metadata_codec() {
        // Empty or Burn-only metadata falls back to default (3x32).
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

        // Round-trip for custom configs including 0 res blocks.
        for config in [
            NNConfig::DEFAULT,
            NNConfig {
                body_num_filters: nz(16),
                body_num_res_blocks: 0,
                value_head_num_filters: nz(2),
                value_head_hidden_layer_size: nz(19),
                policy_head_num_filters: nz(5),
            },
            NNConfig {
                body_num_filters: nz(64),
                body_num_res_blocks: 7,
                value_head_num_filters: nz(6),
                value_head_hidden_layer_size: nz(96),
                policy_head_num_filters: nz(12),
            },
        ] {
            let mut map = burn_only.clone();
            for (k, v) in config.to_metadata() {
                map.insert(k.to_string(), v);
            }
            assert_eq!(NNConfig::from_metadata(&map), Ok(config));
        }

        // Partial metadata is rejected and lists missing keys.
        let full_map: BTreeMap<String, String> = NNConfig::DEFAULT
            .to_metadata()
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        for missing_key in ALL_META_KEYS {
            let mut partial = full_map.clone();
            partial.remove(missing_key);
            let err = NNConfig::from_metadata(&partial).unwrap_err();
            assert!(
                err.contains(missing_key),
                "expected missing key {missing_key} in error: {err}"
            );
        }

        // Zero for positive dims, negative values, and non-integers are rejected.
        for positive_key in [
            META_BODY_NUM_FILTERS,
            META_VALUE_HEAD_NUM_FILTERS,
            META_VALUE_HEAD_HIDDEN_LAYER_SIZE,
            META_POLICY_HEAD_NUM_FILTERS,
        ] {
            for bad in ["0", "-1", "abc"] {
                let mut invalid = full_map.clone();
                invalid.insert(positive_key.to_string(), bad.to_string());
                let err = NNConfig::from_metadata(&invalid).unwrap_err();
                assert!(
                    err.contains(positive_key) && err.contains(bad),
                    "expected key {positive_key} and value {bad} in error: {err}"
                );
            }
        }
        for bad in ["-1", "three"] {
            let mut invalid = full_map.clone();
            invalid.insert(META_BODY_NUM_RES_BLOCKS.to_string(), bad.to_string());
            let err = NNConfig::from_metadata(&invalid).unwrap_err();
            assert!(
                err.contains(META_BODY_NUM_RES_BLOCKS) && err.contains(bad),
                "expected key {META_BODY_NUM_RES_BLOCKS} and value {bad} in error: {err}"
            );
        }
    }

    #[test]
    fn test_nn_config_overrides() {
        assert_eq!(
            NNConfigOverrides::default().resolve_default(),
            NNConfig::DEFAULT
        );

        let partial = NNConfigOverrides {
            body_num_filters: Some(nz(48)),
            body_num_res_blocks: Some(0),
            ..NNConfigOverrides::default()
        };
        let expected_partial = NNConfig {
            body_num_filters: nz(48),
            body_num_res_blocks: 0,
            ..NNConfig::DEFAULT
        };
        assert_eq!(partial.resolve_default(), expected_partial);

        let full = NNConfigOverrides {
            body_num_filters: Some(nz(12)),
            body_num_res_blocks: Some(5),
            value_head_num_filters: Some(nz(3)),
            value_head_hidden_layer_size: Some(nz(20)),
            policy_head_num_filters: Some(nz(6)),
        };
        let expected_full = NNConfig {
            body_num_filters: nz(12),
            body_num_res_blocks: 5,
            value_head_num_filters: nz(3),
            value_head_hidden_layer_size: nz(20),
            policy_head_num_filters: nz(6),
        };
        assert_eq!(full.resolve_default(), expected_full);

        // validate_matches passes when empty or matching.
        assert_eq!(
            NNConfigOverrides::default().validate_matches(expected_full),
            Ok(())
        );
        assert_eq!(full.validate_matches(expected_full), Ok(()));
        assert_eq!(partial.validate_matches(expected_partial), Ok(()));

        // validate_matches reports every mismatch with CLI and checkpoint values.
        let err = full.validate_matches(NNConfig::DEFAULT).unwrap_err();
        for expected_part in [
            "body_num_filters: CLI=12, checkpoint=32",
            "body_num_res_blocks: CLI=5, checkpoint=3",
            "value_head_num_filters: CLI=3, checkpoint=4",
            "value_head_hidden_layer_size: CLI=20, checkpoint=64",
            "policy_head_num_filters: CLI=6, checkpoint=8",
        ] {
            assert!(
                err.contains(expected_part),
                "expected {expected_part:?} in error: {err}"
            );
        }
    }
}
