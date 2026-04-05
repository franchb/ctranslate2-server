use crate::model::ModelManager;
use crate::translator::TranslationPipeline;
use std::sync::Arc;

#[derive(Clone)]
pub struct AppState {
    pub model_manager: Arc<ModelManager>,
    pub pipeline: Option<Arc<TranslationPipeline>>,
}
