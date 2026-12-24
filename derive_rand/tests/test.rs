use derive_rand::Rand;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashSet;

#[derive(PartialEq, Eq, Hash, Debug, Rand)]
enum Struct1 {
    One,
}

#[derive(PartialEq, Eq, Hash, Debug, Rand)]
enum Struct2 {
    One,
    Two,
}

#[derive(PartialEq, Eq, Hash, Debug, Rand)]
enum Struct3 {
    One,
    Two,
    Three,
}

#[test]
fn test_derive() {
    let mut rng = StdRng::seed_from_u64(42);
    for _ in 0..8 {
        assert_eq!(rng.r#gen::<Struct1>(), Struct1::One);
    }

    let mut seen2 = HashSet::new();
    let mut seen3 = HashSet::new();
    for _ in 0..64 {
        seen2.insert(rng.r#gen::<Struct2>());
        seen3.insert(rng.r#gen::<Struct3>());
    }
    assert_eq!(seen2, HashSet::from([Struct2::One, Struct2::Two]));
    assert_eq!(
        seen3,
        HashSet::from([Struct3::One, Struct3::Two, Struct3::Three])
    );
}
