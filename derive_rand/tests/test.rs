use derive_rand::Rand;
use rand::{Rng, thread_rng};

#[derive(PartialEq, Eq, Debug, Rand)]
enum Struct1 {
    One,
}

#[derive(PartialEq, Eq, Debug, Rand)]
enum Struct2 {
    One,
    Two,
}

#[derive(PartialEq, Eq, Debug, Rand)]
enum Struct3 {
    One,
    Two,
    Three,
}

#[test]
fn test_derive() {
    let mut rng = thread_rng();
    rng.r#gen::<Struct1>();
    rng.r#gen::<Struct2>();
    rng.r#gen::<Struct3>();
}
