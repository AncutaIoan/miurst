use anyhow::Result;
use rand::{Rng, rng};
use std::cmp::Ordering;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

// For persistence
use tokio::io::{AsyncReadExt, AsyncWriteExt};

//
// ──────────────────────────────────────────────────────────
//   Data Structures
// ──────────────────────────────────────────────────────────
//

#[derive(Debug, Clone)]
pub struct Node {
    pub embedding: Vec<f32>,
    pub adj_list: Vec<Vec<u32>>, // adjacency per level
}

pub struct Graph {
    pub max_level: i32,
    pub enter_point: Option<usize>,
    pub nodes: Vec<Node>,

    pub m: usize,
    pub ef_construction: usize,

    pub distance: fn(&[f32], &[f32]) -> f32,
}

impl Graph {
    pub fn new(m: usize, ef_construction: usize, distance: fn(&[f32], &[f32]) -> f32) -> Self {
        Self {
            max_level: -1,
            enter_point: None,
            nodes: Vec::new(),
            m,
            ef_construction,
            distance,
        }
    }
}

//
// ──────────────────────────────────────────────────────────
//   Candidate PQ
// ──────────────────────────────────────────────────────────
//
//  - candidates: BinaryHeap<Candidate> as a MIN-heap by distance
//    (we implement Ord so "smaller dist" = "greater")
//  - results:   BinaryHeap<Reverse<Candidate>> as a MAX-heap by distance
//    (wrapping flips the ordering, so top = worst)
//

#[derive(Copy, Clone)]
struct Candidate {
    id: u32,
    dist: f32,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Smaller distance → considered "greater" → BinaryHeap behaves as min-heap.
        other
            .dist
            .partial_cmp(&self.dist)
            .unwrap_or(Ordering::Equal)
    }
}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist
    }
}
impl Eq for Candidate {}

//
// ──────────────────────────────────────────────────────────
//   Level Sampler
// ──────────────────────────────────────────────────────────
//

const MAX_LEVEL: usize = 32; // safety cap, typical for HNSW

impl Graph {
    pub fn sample_level(&self) -> usize {
        if self.m <= 1 {
            return 0;
        }

        let mut rng = rng();
        let mut r: f32 = rng.random();
        if r <= 0.0 {
            r = f32::MIN_POSITIVE;
        }

        let norm = 1.0 / (self.m as f32).ln(); // λ = 1 / ln(M)
        let lvl = (-r.ln() * norm).floor() as usize;
        lvl.min(MAX_LEVEL)
    }
}

//
// ──────────────────────────────────────────────────────────
//   Greedy Search
// ──────────────────────────────────────────────────────────
//

impl Graph {
    fn greedy_search(&self, query: &[f32], start: usize, level: usize) -> usize {
        if level >= self.nodes[start].adj_list.len() {
            return start;
        }

        let mut current = start;

        loop {
            if level >= self.nodes[current].adj_list.len() {
                break;
            }

            // distance to current only once per iteration
            let mut best = current;
            let mut best_dist = (self.distance)(query, &self.nodes[current].embedding);
            let mut changed = false;

            for &nbr in &self.nodes[current].adj_list[level] {
                let nbr = nbr as usize;
                if level >= self.nodes[nbr].adj_list.len() {
                    continue;
                }

                let d = (self.distance)(query, &self.nodes[nbr].embedding);
                if d < best_dist {
                    best = nbr;
                    best_dist = d;
                    changed = true;
                }
            }

            if !changed {
                break;
            }

            current = best;
        }

        current
    }
}

//
// ──────────────────────────────────────────────────────────
//   EF-Search (bottom layer)
// ──────────────────────────────────────────────────────────
//

impl Graph {
    fn ef_search(&self, query: &[f32], start: usize, ef: usize, level: usize) -> Vec<u32> {
        if ef == 0 {
            return Vec::new();
        }

        let n = self.nodes.len();
        if n == 0 {
            return Vec::new();
        }

        // Much faster than HashSet<u32> for dense IDs [0..n)
        let mut visited = vec![false; n];

        let mut candidates: BinaryHeap<Candidate> = BinaryHeap::new(); // min-heap
        let mut results: BinaryHeap<Reverse<Candidate>> = BinaryHeap::new(); // max-heap

        let d0 = (self.distance)(query, &self.nodes[start].embedding);
        let entry = Candidate {
            id: start as u32,
            dist: d0,
        };

        candidates.push(entry);
        results.push(Reverse(entry));
        visited[start] = true;

        while let Some(current) = candidates.pop() {
            let worst = results.peek().unwrap().0.dist;

            // If the best candidate is worse than the worst result
            // AND we already have ef results, we can stop.
            if current.dist > worst && results.len() >= ef {
                break;
            }

            let cid = current.id as usize;

            if level >= self.nodes[cid].adj_list.len() {
                continue;
            }

            for &nbr in &self.nodes[cid].adj_list[level] {
                let nidx = nbr as usize;
                if nidx >= n {
                    continue;
                }
                if visited[nidx] {
                    continue;
                }
                visited[nidx] = true;

                let d = (self.distance)(query, &self.nodes[nidx].embedding);
                let cand = Candidate { id: nbr, dist: d };

                if results.len() < ef {
                    results.push(Reverse(cand));
                    candidates.push(cand);
                } else if d < results.peek().unwrap().0.dist {
                    // better than current worst; replace worst
                    results.pop();
                    results.push(Reverse(cand));
                    candidates.push(cand);
                }
            }
        }

        // Extract candidates sorted by distance ascending
        results
            .into_sorted_vec()
            .into_iter()
            .map(|Reverse(c)| c.id)
            .collect()
    }
}

//
// ──────────────────────────────────────────────────────────
//   Neighbor Selection
// ──────────────────────────────────────────────────────────
//

impl Graph {
    fn select_neighbors(&self, query: &[f32], candidates: &[u32]) -> Vec<u32> {
        // (id, dist(query, id)) sorted by dist
        let mut sorted: Vec<(u32, f32)> = candidates
            .iter()
            .map(|&id| {
                let dist = (self.distance)(query, &self.nodes[id as usize].embedding);
                (id, dist)
            })
            .collect();

        sorted.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

        let mut selected = Vec::new();

        for (id, dist) in sorted {
            let mut good = true;

            for &sid in &selected {
                let d2 = (self.distance)(
                    &self.nodes[id as usize].embedding,
                    &self.nodes[sid as usize].embedding,
                );
                if d2 < dist {
                    good = false;
                    break;
                }
            }

            if good {
                selected.push(id);
                if selected.len() == self.m {
                    break;
                }
            }
        }

        selected
    }
}

//
// ──────────────────────────────────────────────────────────
//   Connect + Prune
// ──────────────────────────────────────────────────────────
//

impl Graph {
    fn connect(&mut self, a: usize, b: usize, level: usize) {
        if level >= self.nodes[a].adj_list.len() || level >= self.nodes[b].adj_list.len() {
            return;
        }

        // dedupe a → b
        if !self.nodes[a].adj_list[level].contains(&(b as u32)) {
            self.nodes[a].adj_list[level].push(b as u32);
        }

        // dedupe b → a
        if !self.nodes[b].adj_list[level].contains(&(a as u32)) {
            self.nodes[b].adj_list[level].push(a as u32);
        }

        self.prune(a, level);
        self.prune(b, level);
    }

    fn prune(&mut self, node: usize, level: usize) {
        let neigh = self.nodes[node].adj_list[level].clone();
        if neigh.len() > self.m {
            let pruned = self.select_neighbors(&self.nodes[node].embedding, &neigh);
            self.nodes[node].adj_list[level] = pruned;
        }
    }
}

//
// ──────────────────────────────────────────────────────────
//   INSERT
// ──────────────────────────────────────────────────────────
//

impl Graph {
    pub fn insert(&mut self, embedding: Vec<f32>) -> usize {
        let new_level = self.sample_level();
        let new_id = self.nodes.len();

        self.nodes.push(Node {
            embedding,
            adj_list: vec![Vec::new(); new_level + 1],
        });

        // First node
        if self.enter_point.is_none() {
            self.enter_point = Some(new_id);
            self.max_level = new_level as i32;
            return new_id;
        }

        let mut curr = self.enter_point.unwrap();

        // descend from top to new_level+1 using greedy search
        for layer in ((new_level + 1)..=self.max_level as usize).rev() {
            curr = self.greedy_search(&self.nodes[new_id].embedding, curr, layer);
        }

        // connect on levels [0..=new_level]
        for layer in (0..=new_level).rev() {
            let neighbors = self.ef_search(
                &self.nodes[new_id].embedding,
                curr,
                self.ef_construction,
                layer,
            );

            if neighbors.is_empty() {
                continue;
            }

            let selected = self.select_neighbors(&self.nodes[new_id].embedding, &neighbors);
            if selected.is_empty() {
                continue;
            }

            for &nbr in &selected {
                self.connect(new_id, nbr as usize, layer);
            }

            curr = selected[0] as usize;
        }

        if new_level as i32 > self.max_level {
            self.max_level = new_level as i32;
            self.enter_point = Some(new_id);
        }

        new_id
    }
}

//
// ──────────────────────────────────────────────────────────
//   SEARCH
// ──────────────────────────────────────────────────────────
//

impl Graph {
    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Vec<u32> {
        let enter = match self.enter_point {
            Some(e) => e,
            None => return Vec::new(),
        };

        if k == 0 {
            return Vec::new();
        }

        let mut curr = enter;

        for layer in (1..=self.max_level).rev() {
            curr = self.greedy_search(query, curr, layer as usize);
        }

        let ef_final = ef.max(k);
        let res = self.ef_search(query, curr, ef_final, 0);

        res.into_iter().take(k).collect()
    }
}

//
// ──────────────────────────────────────────────────────────
//   PERSISTENCE: save() + load()
// ──────────────────────────────────────────────────────────
//

impl Graph {
    pub async fn save(&self, path: &str) -> Result<()> {
        let mut file = tokio::fs::File::create(path).await?;

        file.write_i32_le(self.max_level).await?;
        let enter = self.enter_point.unwrap_or(usize::MAX);
        file.write_u32_le(enter as u32).await?;

        file.write_u32_le(self.nodes.len() as u32).await?;

        for n in &self.nodes {
            file.write_u32_le(n.embedding.len() as u32).await?;
            for &v in &n.embedding {
                file.write_f32_le(v).await?;
            }

            file.write_u32_le(n.adj_list.len() as u32).await?;
            for layer in &n.adj_list {
                file.write_u32_le(layer.len() as u32).await?;
                for &nbr in layer {
                    file.write_u32_le(nbr).await?;
                }
            }
        }

        Ok(())
    }

    pub async fn load(path: &str, distance: fn(&[f32], &[f32]) -> f32) -> Result<Self> {
        let mut file = tokio::fs::File::open(path).await?;

        let max_level = file.read_i32_le().await?;
        let enter_raw = file.read_u32_le().await?;

        let enter_point = if enter_raw == u32::MAX {
            None
        } else {
            Some(enter_raw as usize)
        };

        let num_nodes = file.read_u32_le().await? as usize;
        let mut nodes = Vec::with_capacity(num_nodes);

        for _ in 0..num_nodes {
            let emb_len = file.read_u32_le().await? as usize;

            let mut embedding = Vec::with_capacity(emb_len);
            for _ in 0..emb_len {
                embedding.push(file.read_f32_le().await?);
            }

            let num_layers = file.read_u32_le().await? as usize;

            let mut adj_list = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                let c = file.read_u32_le().await? as usize;
                let mut layer = Vec::with_capacity(c);
                for _ in 0..c {
                    layer.push(file.read_u32_le().await?);
                }
                adj_list.push(layer);
            }

            nodes.push(Node {
                embedding,
                adj_list,
            });
        }

        Ok(Self {
            max_level,
            enter_point,
            nodes,
            m: 16,
            ef_construction: 64,
            distance,
        })
    }
}

//
// l2 distance helper (exported)
//

pub fn l2(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "Embedding dimension mismatch!");

    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum()
}
