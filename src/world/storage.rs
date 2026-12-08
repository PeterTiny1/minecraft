use std::{collections::HashMap, sync::Arc};
use vek::Vec3;

use crate::{
    block::BlockType, world::{
        CHUNK_HEIGHT_I32, block_index, math::{AoNeighborChunks, BlockTarget, ChunkCoord, resolve_block_target}, types::ChunkDataStorage, world_to_chunk_pos,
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

        let mut outcome = BlockUpdateOutcome {
            dirty_chunks: Vec::with_capacity(
                1 + match ao_neighbors {
                    AoNeighborChunks::None => 0,
                    AoNeighborChunks::Edge(_) => 1,
                    AoNeighborChunks::Corner { .. } => 3,
                },
            ),
        };

        // Self always re-meshes
        outcome.dirty_chunks.push(chunk_loc);

        // Re-mesh direct AND diagonal neighbor chunks affected by corner AO
        let mut push_if_loaded = |[offset_x, offset_z]: ChunkCoord| {
            let n_loc = [chunk_loc[0] + offset_x, chunk_loc[1] + offset_z];
            if self.data.contains_key(&n_loc) {
                outcome.dirty_chunks.push(n_loc);
            }
        };

        match ao_neighbors {
            AoNeighborChunks::None => {}
            AoNeighborChunks::Edge(offset) => push_if_loaded(offset),
            AoNeighborChunks::Corner {
                along_x,
                along_z,
                diagonal,
            } => {
                push_if_loaded(along_x);
                push_if_loaded(along_z);
                push_if_loaded(diagonal);
            }
        }

        Some(outcome)
    }
}
