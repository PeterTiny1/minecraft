use std::{collections::HashMap, sync::Arc};
use vek::Vec3;

use crate::{
    block::BlockType,
    world::{
        CHUNK_HEIGHT_I32, block_index,
        math::{AoNeighborChunks, BlockTarget, ChunkCoord, resolve_block_target},
        types::ChunkDataStorage,
        world_to_chunk_pos,
    },
};

/// Chunks affected by a block modification that require re-meshing.
#[derive(Debug, Default)]
pub struct BlockUpdateOutcome {
    pub dirty_chunks: Vec<[i32; 2]>,
}

#[derive(Default)]
pub struct WorldStorage {
    pub data: ChunkDataStorage,
}

impl WorldStorage {
    pub fn new() -> Self {
        Self {
            data: HashMap::new(),
        }
    }

    #[must_use]
    pub fn get_block(&self, pos: Vec3<i32>) -> Option<BlockType> {
        if pos.y < 0 || pos.y >= CHUNK_HEIGHT_I32 {
            return None;
        }
        let (chunk_loc, [local_x, local_y, local_z]) = world_to_chunk_pos(pos.x, pos.y, pos.z);
        let chunk = self.data.get(&chunk_loc)?;
        Some(chunk.contents[block_index(local_x, local_y, local_z)])
    }

    fn collect_dirty_chunks(
        &self,
        chunk_loc: ChunkCoord,
        ao_neighbors: AoNeighborChunks,
    ) -> Vec<ChunkCoord> {
        let mut dirty_chunks = Vec::with_capacity(1 + ao_neighbors.len());
        // Modified chunk always re-meshes.
        dirty_chunks.push(chunk_loc);

        // Include loaded edge and diagonal neighbors affected by AO.
        ao_neighbors.for_each(|[offset_x, offset_z]| {
            let n_loc = [chunk_loc[0] + offset_x, chunk_loc[1] + offset_z];
            if self.data.contains_key(&n_loc) {
                dirty_chunks.push(n_loc);
            }
        });

        dirty_chunks
    }

    pub fn set_block(
        &mut self,
        target_pos: Vec3<i32>,
        block: BlockType,
    ) -> Option<BlockUpdateOutcome> {
        let BlockTarget {
            chunk: chunk_loc,
            index,
            ao_neighbors,
        } = resolve_block_target(target_pos)?;
        let chunk_arc = self.data.get_mut(&chunk_loc)?;
        let chunk = Arc::make_mut(chunk_arc);

        if chunk.contents[index] == block {
            return None;
        }

        chunk.contents[index] = block;

        Some(BlockUpdateOutcome {
            dirty_chunks: self.collect_dirty_chunks(chunk_loc, ao_neighbors),
        })
    }
}
