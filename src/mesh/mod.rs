mod builder;
mod textures;

use std::sync::Arc;

pub use builder::ChunkMeshBuilder;

use crate::{
    ChunkData,
    renderer::{CompactVertex, Vertex},
};

#[derive(Clone)]
pub struct MeshPass<V> {
    pub vertices: Vec<V>,
    pub indices: Vec<u32>,
}

impl<V> MeshPass<V> {
    fn with_capacity(vertex_cap: usize, index_cap: usize) -> Self {
        Self {
            vertices: Vec::with_capacity(vertex_cap),
            indices: Vec::with_capacity(index_cap),
        }
    }

    #[inline]
    fn extend_indices(&mut self, base_indices: &[u32]) {
        let base_len = u32::try_from(self.vertices.len()).expect("Vertex count exceeded u32 limit");
        self.indices
            .extend(base_indices.iter().map(|i| *i + base_len));
    }

    #[inline]
    fn push_geometry(&mut self, base_indices: &[u32], verts: &[V])
    where
        V: Copy,
    {
        self.extend_indices(base_indices);
        self.vertices.extend_from_slice(verts);
    }
}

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
