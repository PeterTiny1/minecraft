mod builder;
mod textures;

use std::sync::Arc;

pub use builder::ChunkMeshBuilder;

use crate::{
    ChunkData, mesh::builder::MeshPass, renderer::{CompactVertex, Vertex},
};

#[derive(Clone)]
pub struct Data {
    pub opaque_pass: MeshPass<CompactVertex>,
    pub cutout_nocull_pass: MeshPass<Vertex>,
    pub translucent_pass: MeshPass<Vertex>,
}

pub struct LocatedChunk {
    pub loc: [i32; 2],
    pub data: Arc<ChunkData>,
}

pub struct Job {
    pub chunk: LocatedChunk,
    pub neighbours: Vec<LocatedChunk>,
}

pub struct Completed {
    pub loc: [i32; 2],
    pub data: Data,
}

pub type Worker = crate::worker::GenericWorker<Job, Completed>;
