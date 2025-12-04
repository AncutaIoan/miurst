#![allow(dead_code)]

use rand::{Rng, rng};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

use serde::{Serialize, Deserialize};
use tokio::fs;
use anyhow::Result;

//
// ──────────────────────────────────────────────────────────
//   Graph + Node Data Structures
// ──────────────────────────────────────────────────────────
//
pub fn l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

pub struct Node {
    pub embedding: Vec<f32>,
    pub adj_list: Vec<Vec<usize>>,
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
//   Serializable Graph + Node
// ──────────────────────────────────────────────────────────
//

#[derive(Serialize, Deserialize)]
pub struct SerNode {
    pub embedding: Vec<f32>,
    pub adj_list: Vec<Vec<usize>>,
}

#[derive(Serialize, Deserialize)]
pub struct SerGraph {
    pub max_level: i32,
    pub enter_point: Option<usize>,
    pub nodes: Vec<SerNode>,

    pub m: usize,
    pub ef_construction: usize,
}

impl Graph {
    pub fn to_serializable(&self) -> SerGraph {
        let nodes = self.nodes.iter().map(|n| SerNode {
            embedding: n.embedding.clone(),
            adj_list: n.adj_list.clone(),
        }).collect();

        SerGraph {
            max_level: self.max_level,
            enter_point: self.enter_point,
            nodes,
            m: self.m,
            ef_construction: self.ef_construction,
        }
    }

    pub fn from_serializable(s: SerGraph, distance: fn(&[f32], &[f32]) -> f32) -> Self {
        let nodes = s.nodes.into_iter().map(|sn| Node {
            embedding: sn.embedding,
            adj_list: sn.adj_list,
        }).collect();

        Graph {
            max_level: s.max_level,
            enter_point: s.enter_point,
            nodes,
            m: s.m,
            ef_construction: s.ef_construction,
            distance,
        }
    }

    pub async fn save(&self, path: &str) -> Result<()> {
        let json = serde_json::to_string_pretty(&self.to_serializable())?;
        fs::write(path, json).await?;
        Ok(())
    }

    pub async fn load(path: &str, distance: fn(&[f32], &[f32]) -> f32) -> Result<Self> {
        let txt = fs::read_to_string(path).await?;
        let s: SerGraph = serde_json::from_str(&txt)?;
        Ok(Graph::from_serializable(s, distance))
    }
}

//
// ──────────────────────────────────────────────────────────
//   HNSW Core Logic (unchanged)
// ──────────────────────────────────────────────────────────
//

#[derive(Copy, Clone)]
struct Candidate {
    id: usize,
    dist: f32,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other.dist.partial_cmp(&self.dist).unwrap()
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

        let norm = 1.0 / (self.m as f32).ln();
        (-r.ln() * norm).floor() as usize
    }
}

impl Graph {
    fn greedy_search(&self, query: &[f32], start: usize, level: usize) -> usize {
        if level >= self.nodes[start].adj_list.len() {
            return start;
        }

        let mut current = start;

        loop {
            let mut changed = false;

            if level >= self.nodes[current].adj_list.len() {
                break;
            }

            for &nbr in &self.nodes[current].adj_list[level] {
                if level >= self.nodes[nbr].adj_list.len() {
                    continue;
                }

                let dc = (self.distance)(query, &self.nodes[current].embedding);
                let dn = (self.distance)(query, &self.nodes[nbr].embedding);

                if dn < dc {
                    current = nbr;
                    changed = true;
                }
            }

            if !changed {
                break;
            }
        }

        current
    }
}

impl Graph {
    fn ef_search(&self, query: &[f32], start: usize, ef: usize, level: usize) -> Vec<usize> {
        let mut visited = HashSet::new();
        let mut candidates = BinaryHeap::new();
        let mut results = BinaryHeap::new();

        let d0 = (self.distance)(query, &self.nodes[start].embedding);
        let start_cand = Candidate { id: start, dist: d0 };

        candidates.push(start_cand);
        results.push(start_cand);
        visited.insert(start);

        while let Some(Candidate { id, .. }) = candidates.pop() {
            let best = results.peek().unwrap().dist;

            if candidates.peek().map_or(false, |c| c.dist > best) {
                break;
            }

            if level >= self.nodes[id].adj_list.len() {
                continue;
            }

            for &nbr in &self.nodes[id].adj_list[level] {
                if visited.insert(nbr) {
                    let d = (self.distance)(query, &self.nodes[nbr].embedding);
                    let c2 = Candidate { id: nbr, dist: d };

                    if results.len() < ef {
                        results.push(c2);
                        candidates.push(c2);
                    } else if d < results.peek().unwrap().dist {
                        results.pop();
                        results.push(c2);
                        candidates.push(c2);
                    }
                }
            }
        }

        results.into_sorted_vec().into_iter().map(|c| c.id).collect()
    }
}

impl Graph {
    fn select_neighbors(&self, query: &[f32], candidates: &[usize]) -> Vec<usize> {
        let mut sorted: Vec<(usize, f32)> = candidates
            .iter()
            .map(|&id| (id, (self.distance)(query, &self.nodes[id].embedding)))
            .collect();

        sorted.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

        let mut selected:Vec<usize> = Vec::new();

        for (id, dist) in sorted {
            let mut good = true;

            for &sid in &selected {
                let d2 = (self.distance)(&self.nodes[id].embedding, &self.nodes[sid].embedding);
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

impl Graph {
    fn connect(&mut self, a: usize, b: usize, level: usize) {
        if level >= self.nodes[a].adj_list.len() || level >= self.nodes[b].adj_list.len() {
            return;
        }

        self.nodes[a].adj_list[level].push(b);
        self.nodes[b].adj_list[level].push(a);

        self.prune(a, level);
        self.prune(b, level);
    }

    fn prune(&mut self, node: usize, level: usize) {
        if self.nodes[node].adj_list[level].len() > self.m {
            let pruned = self.select_neighbors(
                &self.nodes[node].embedding,
                &self.nodes[node].adj_list[level],
            );
            self.nodes[node].adj_list[level] = pruned;
        }
    }
}

impl Graph {
    pub fn insert(&mut self, embedding: Vec<f32>) -> usize {
        let new_level = self.sample_level();
        let new_id = self.nodes.len();

        self.nodes.push(Node {
            embedding,
            adj_list: vec![Vec::new(); new_level + 1],
        });

        if self.enter_point.is_none() {
            self.enter_point = Some(new_id);
            self.max_level = new_level as i32;
            return new_id;
        }

        let mut curr = self.enter_point.unwrap();

        for layer in ((new_level + 1)..=self.max_level as usize).rev() {
            curr = self.greedy_search(&self.nodes[new_id].embedding, curr, layer);
        }

        for layer in (0..=new_level).rev() {
            let neighbors = self.ef_search(&self.nodes[new_id].embedding, curr, self.ef_construction, layer);

            let valid: Vec<usize> = neighbors
                .into_iter()
                .filter(|&nid| layer < self.nodes[nid].adj_list.len())
                .collect();

            if valid.is_empty() {
                continue;
            }

            let selected = self.select_neighbors(&self.nodes[new_id].embedding, &valid);

            for &nbr in &selected {
                if layer < self.nodes[nbr].adj_list.len() {
                    self.connect(new_id, nbr, layer);
                }
            }

            curr = selected[0];
        }

        if new_level as i32 > self.max_level {
            self.max_level = new_level as i32;
            self.enter_point = Some(new_id);
        }

        new_id
    }
}

impl Graph {
    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Vec<usize> {
        let mut curr = self.enter_point.unwrap();

        for layer in (1..=self.max_level).rev() {
            curr = self.greedy_search(query, curr, layer as usize);
        }

        let candidates = self.ef_search(query, curr, ef, 0);
        candidates.into_iter().take(k).collect()
    }
}


// #[cfg(test)]
// mod tests {
//     use super::*;
//
//     fn l2(a: &[f32], b: &[f32]) -> f32 {
//         a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
//     }
//
//     //
//     // BASIC SANITY TEST: insert many nodes without panic
//     //
//     #[test]
//     fn test_insert_many_no_panic() {
//         let mut g = Graph::new(8, 32, l2);
//
//         for i in 0..200 {
//             g.insert(vec![i as f32, i as f32]);
//         }
//
//         assert_eq!(g.nodes.len(), 200);
//     }
//
//     //
//     // LAYER INVARIANT: adj_list.len() MUST equal level + 1
//     //
//     #[test]
//     fn test_layer_invariant() {
//         let mut g = Graph::new(8, 32, l2);
//
//         for i in 0..100 {
//             g.insert(vec![i as f32, (100 - i) as f32]);
//         }
//
//         for (id, n) in g.nodes.iter().enumerate() {
//             for (layer, neighs) in n.adj_list.iter().enumerate() {
//                 for &nbr in neighs {
//                     assert!(
//                         layer < g.nodes[nbr].adj_list.len(),
//                         "Invalid neighbor reference at node {} layer {}",
//                         id,
//                         layer
//                     );
//                 }
//             }
//         }
//     }
//
//     //
//     // SEARCH SANITY: real HNSW returns *some* result, but not guaranteed best
//     //
//     #[test]
//     fn test_search_returns_nonempty() {
//         let mut g = Graph::new(8, 32, l2);
//
//         for i in 0..50 {
//             g.insert(vec![i as f32, 0.0]);
//         }
//
//         let r = g.search(&[10.0, 0.0], 5, 32);
//
//         // REAL HNSW: we cannot guarantee 5 results
//         assert!(!r.is_empty());
//     }
//
//     //
//     // SEARCH ACCURACY IMPROVES WITH EF (probabilistically)
//     //
//     #[test]
//     fn test_ef_improves_accuracy_probabilistic() {
//         let mut g = Graph::new(16, 32, l2);
//
//         // Two clusters
//         for i in 0..50 {
//             g.insert(vec![i as f32, 0.0]); // cluster A
//             g.insert(vec![100.0 + i as f32, 0.0]); // cluster B
//         }
//
//         let query = vec![2.0, 0.0];
//
//         let r_small = g.search(&query, 1, 4);
//         let r_big = g.search(&query, 1, 64);
//
//         let d_small = l2(&query, &g.nodes[r_small[0]].embedding);
//         let d_big = l2(&query, &g.nodes[r_big[0]].embedding);
//
//         // PROBABILISTIC: allow d_big == d_small (equal or better)
//         assert!(
//             d_big <= d_small + 1e-6,
//             "Expected EF=64 to be >= accuracy of EF=4"
//         );
//     }
//
//     #[test]
//     fn test_distance_l2() {
//         let d = l2(&[0.0, 0.0], &[3.0, 4.0]);
//         assert!((d - 25.0).abs() < 1e-6);
//     }
//
//     #[test]
//     fn test_distance_identical() {
//         let d = l2(&[1.0, 2.0], &[1.0, 2.0]);
//         assert_eq!(d, 0.0);
//     }
//
//     #[test]
//     fn test_sample_level_no_panic() {
//         let g = Graph::new(8, 32, l2);
//         for _ in 0..1000 {
//             let lvl = g.sample_level();
//             assert!(lvl < 1000); // sanity
//         }
//     }
//
//     #[test]
//     fn test_sample_level_distribution() {
//         let g = Graph::new(8, 32, l2);
//
//         let mut high = 0;
//         for _ in 0..10_000 {
//             if g.sample_level() >= 3 {
//                 high += 1;
//             }
//         }
//
//         // should be small probability
//         assert!(high < 4000);
//     }
//
//     #[test]
//     fn test_node_initialization() {
//         let mut g = Graph::new(8, 32, l2);
//
//         let id = g.insert(vec![0.0, 0.0]);
//
//         let n = &g.nodes[id];
//
//         assert_eq!(n.embedding, vec![0.0, 0.0]);
//     }
//
//     #[test]
//     fn test_insert_single() {
//         let mut g = Graph::new(8, 32, l2);
//         let id = g.insert(vec![1.0, 2.0]);
//         assert_eq!(id, 0);
//         assert_eq!(g.enter_point, Some(0));
//     }
//
//     #[test]
//     fn test_insert_duplicate_vectors() {
//         let mut g = Graph::new(8, 32, l2);
//
//         let a = g.insert(vec![1.0, 1.0]);
//         let b = g.insert(vec![1.0, 1.0]);
//         let c = g.insert(vec![1.0, 1.0]);
//
//         assert_eq!(g.nodes.len(), 3);
//         assert!(g.nodes[a].adj_list[0].len() > 0);
//         assert!(g.nodes[b].adj_list[0].len() > 0);
//         assert!(g.nodes[c].adj_list[0].len() > 0);
//     }
//
//     #[test]
//     fn test_insert_line_distribution() {
//         let mut g = Graph::new(8, 32, l2);
//
//         for i in 0..100 {
//             g.insert(vec![i as f32, 0.0]);
//         }
//
//         assert_eq!(g.nodes.len(), 100);
//     }
//
//     #[test]
//     fn test_greedy_search_self_return_on_missing_layer() {
//         let mut g = Graph::new(8, 32, l2);
//
//         let a = g.insert(vec![0.0, 0.0]);
//         g.insert(vec![10.0, 0.0]);
//
//         // force call on non-existing high layer
//         let out = g.greedy_search(&[0.1, 0.1], a, 99);
//
//         assert_eq!(out, a, "greedy_search should return start when layer missing");
//     }
//
//     #[test]
//     fn test_greedy_search_improves_position() {
//         let mut g = Graph::new(8, 32, l2);
//
//         let a = g.insert(vec![0.0, 0.0]);
//         let b = g.insert(vec![1.0, 0.0]);
//         let c = g.insert(vec![2.0, 0.0]);
//
//         let out = g.greedy_search(&[1.1, 0.0], c, 0);
//
//         assert!(out == b || out == a);
//     }
//
//     #[test]
//     fn test_connect_symmetric() {
//         let mut g = Graph::new(8, 32, l2);
//
//         let a = g.insert(vec![0.0, 0.0]);
//         let b = g.insert(vec![1.0, 0.0]);
//
//         g.connect(a, b, 0);
//
//         assert!(g.nodes[a].adj_list[0].contains(&b));
//         assert!(g.nodes[b].adj_list[0].contains(&a));
//     }
//
//     #[test]
//     fn test_connect_invalid_layer_safe() {
//         let mut g = Graph::new(8, 32, l2);
//
//         let a = g.insert(vec![0.0, 0.0]);
//         let b = g.insert(vec![10.0, 0.0]);
//
//         // connecting at random invalid high layer must not panic
//         g.connect(a, b, 9999);
//     }
//
//     #[test]
//     fn test_select_neighbors_limit() {
//         let mut g = Graph::new(3, 32, l2);
//
//         // Insert a center point
//         let center = g.insert(vec![0.0, 0.0]);
//
//         // Insert many neighbors
//         let mut neighbors = Vec::new();
//         for i in 1..20 {
//             neighbors.push(g.insert(vec![i as f32, 0.0]));
//         }
//
//         let selected = g.select_neighbors(&g.nodes[center].embedding, &neighbors);
//
//         assert!(
//             selected.len() <= g.m,
//             "select_neighbors must cap neighbors at M"
//         );
//     }
//
//     #[test]
//     fn test_select_neighbors_prefers_closer() {
//         let mut g = Graph::new(3, 32, l2);
//
//         let center = g.insert(vec![0.0, 0.0]);
//         let a = g.insert(vec![1.0, 0.0]);
//         let b = g.insert(vec![10.0, 0.0]);
//
//         let selected = g.select_neighbors(&g.nodes[center].embedding, &[a, b]);
//
//         assert!(
//             selected.contains(&a),
//             "Closer neighbor must be selected"
//         );
//     }
//
//     #[test]
//     fn test_search_nonempty() {
//         let mut g = Graph::new(8, 32, l2);
//
//         for i in 0..50 {
//             g.insert(vec![i as f32, 0.0]);
//         }
//
//         let r = g.search(&[11.0, 0.0], 5, 32);
//
//         assert!(!r.is_empty());
//     }
//
//     #[test]
//     fn test_search_monotonic_improvement() {
//         let mut g = Graph::new(8, 32, l2);
//
//         for i in 0..100 {
//             g.insert(vec![i as f32, 0.0]);
//         }
//
//         let q = vec![12.0, 0.0];
//
//         let r_small = g.search(&q, 1, 4);
//         let r_big   = g.search(&q, 1, 64);
//
//         let d_small = l2(&q, &g.nodes[r_small[0]].embedding);
//         let d_big   = l2(&q, &g.nodes[r_big[0]].embedding);
//
//         assert!(
//             d_big <= d_small + 1e-6,
//             "Larger ef should not be less accurate"
//         );
//     }
//
//     #[test]
//     fn test_massive_insert_and_search_no_panic() {
//         let mut g = Graph::new(16, 64, l2);
//
//         for i in 0..2000 {
//             g.insert(vec![(i % 300) as f32, (i / 3) as f32]);
//         }
//
//         for i in 0..100 {
//             let _ = g.search(&[i as f32, 0.0], 10, 64);
//         }
//     }
// }
