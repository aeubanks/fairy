mod checkpoint;
mod eval;
mod game;
mod mcts;
#[cfg(test)]
mod test_support;
mod train;

pub use eval::{DEFAULT_INFERENCE_BATCH_SIZE, MatchConfig, play_match};
pub use game::{DrawReason, GameState, GameTermination};
pub use mcts::{DEFAULT_FULL_SEARCH_PROB, NnMove, NnPlayer, PlayoutCap};
pub use train::{
    DEFAULT_BATCH_SIZE, DEFAULT_REPLAY_BUFFER_CAPACITY, DEFAULT_TRAINING_STEPS_PER_EPOCH,
    TrainAiConfig, train_ai,
};
