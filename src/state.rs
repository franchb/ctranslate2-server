#[cfg(feature = "ct2")]
use crate::model::ModelManager;
use crate::translator::TranslationPipeline;
use std::sync::Arc;

#[derive(Clone)]
pub struct AppState {
    #[cfg(feature = "ct2")]
    pub model_manager: Arc<ModelManager>,
    pub pipeline: Option<Arc<TranslationPipeline>>,
}
