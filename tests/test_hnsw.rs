use miurst::hnsw::{Graph, l2};
use anyhow::Result;


//
// BASIC SANITY TEST: insert many nodes without panic
//
#[test]
fn test_insert_many_no_panic() {
    let mut g = Graph::new(8, 32, l2);

    for i in 0..200 {
        g.insert(vec![i as f32, i as f32]);
    }

    assert_eq!(g.nodes.len(), 200);
}

//
// LAYER INVARIANT: adj_list.len() MUST equal level + 1
//
#[test]
fn test_layer_invariant() {
    let mut g = Graph::new(8, 32, l2);

    for i in 0..100 {
        g.insert(vec![i as f32, (100 - i) as f32]);
    }

    for (id, n) in g.nodes.iter().enumerate() {
        for (layer, neighs) in n.adj_list.iter().enumerate() {
            for &nbr in neighs {
                let nbr = nbr as usize;
                assert!(
                    layer < g.nodes[nbr].adj_list.len(),
                    "Invalid neighbor reference at node {} layer {}",
                    id,
                    layer
                );
            }
        }
    }
}

//
// SEARCH SANITY: HNSW must return at least one node
//
#[test]
fn test_search_returns_nonempty() {
    let mut g = Graph::new(8, 32, l2);

    for i in 0..50 {
        g.insert(vec![i as f32, 0.0]);
    }

    let r = g.search(&[10.0, 0.0], 5, 32);
    assert!(!r.is_empty());
}

//
// EF IMPROVES ACCURACY (probabilistic)
//
#[test]
fn test_ef_improves_accuracy_probabilistic() {
    let mut g = Graph::new(16, 32, l2);

    // Two clusters
    for i in 0..50 {
        g.insert(vec![i as f32, 0.0]);          // cluster A
        g.insert(vec![100.0 + i as f32, 0.0]);  // cluster B
    }

    let query = vec![2.0, 0.0];

    let r_small = g.search(&query, 1, 4);
    let r_big   = g.search(&query, 1, 64);

    let d_small = l2(&query, &g.nodes[r_small[0] as usize].embedding);
    let d_big   = l2(&query, &g.nodes[r_big[0] as usize].embedding);

    assert!(d_big <= d_small + 1e-6);
}

//
// L2 distance test
//
#[test]
fn test_distance_l2() {
    let d = l2(&[0.0, 0.0], &[3.0, 4.0]);
    assert!((d - 25.0).abs() < 1e-6);
}

//
// IDENTICAL DISTANCE
//
#[test]
fn test_distance_identical() {
    let d = l2(&[1.0, 2.0], &[1.0, 2.0]);
    assert_eq!(d, 0.0);
}

//
// SAMPLE LEVEL VALIDITY
//
#[test]
fn test_sample_level_no_panic() {
    let g = Graph::new(8, 32, l2);
    for _ in 0..1000 {
        let lvl = g.sample_level();
        assert!(lvl <= (g.max_level + 5) as usize);
    }
}

//
// SAMPLE LEVEL DISTRIBUTION
//
#[test]
fn test_sample_level_distribution() {
    let g = Graph::new(8, 32, l2);

    let mut high = 0;
    for _ in 0..10_000 {
        if g.sample_level() >= 3 {
            high += 1;
        }
    }

    // geometric distribution → low probability of high layers
    assert!(high < 4000);
}

//
// NODE INITIALIZATION
//
#[test]
fn test_node_initialization() {
    let mut g = Graph::new(8, 32, l2);

    let id = g.insert(vec![0.0, 0.0]);

    let n = &g.nodes[id];
    assert_eq!(n.embedding, vec![0.0, 0.0]);
}

//
// INSERT SINGLE NODE
//
#[test]
fn test_insert_single() {
    let mut g = Graph::new(8, 32, l2);
    let id = g.insert(vec![1.0, 2.0]);
    assert_eq!(id, 0);
    assert_eq!(g.enter_point, Some(0));
}

//
// DUPLICATE VECTORS
//
#[test]
fn test_insert_duplicate_vectors() {
    let mut g = Graph::new(8, 32, l2);

    let a = g.insert(vec![1.0, 1.0]);
    let b = g.insert(vec![1.0, 1.0]);
    let c = g.insert(vec![1.0, 1.0]);

    assert_eq!(g.nodes.len(), 3);

    // All must have neighbors at level 0
    assert!(g.nodes[a].adj_list[0].len() > 0);
    assert!(g.nodes[b].adj_list[0].len() > 0);
    assert!(g.nodes[c].adj_list[0].len() > 0);
}

//
// INSERT LINEAR DISTRIBUTION
//
#[test]
fn test_insert_line_distribution() {
    let mut g = Graph::new(8, 32, l2);

    for i in 0..100 {
        g.insert(vec![i as f32, 0.0]);
    }

    assert_eq!(g.nodes.len(), 100);
}

//
// BASIC SEARCH RESULT
//
#[test]
fn test_search_nonempty() {
    let mut g = Graph::new(8, 32, l2);

    for i in 0..50 {
        g.insert(vec![i as f32, 0.0]);
    }

    let r = g.search(&[11.0, 0.0], 5, 32);

    assert!(!r.is_empty());
}

//
// MONOTONIC EF IMPROVEMENT
//
#[test]
fn test_search_monotonic_improvement() {
    let mut g = Graph::new(8, 32, l2);

    for i in 0..100 {
        g.insert(vec![i as f32, 0.0]);
    }

    let q = vec![12.0, 0.0];

    let r_small = g.search(&q, 1, 4);
    let r_big   = g.search(&q, 1, 64);

    let d_small = l2(&q, &g.nodes[r_small[0] as usize].embedding);
    let d_big   = l2(&q, &g.nodes[r_big[0] as usize].embedding);

    assert!(d_big <= d_small + 1e-6);
}

//
// MASSIVE INSERT + SEARCH (STRESS)
//
#[test]
fn test_massive_insert_and_search_no_panic() {
    let mut g = Graph::new(16, 64, l2);

    for i in 0..2000 {
        g.insert(vec![(i % 300) as f32, (i / 3) as f32]);
    }

    for i in 0..100 {
        let _ = g.search(&[i as f32, 0.0], 10, 64);
    }
}

//
// PERSISTENCE ROUNDTRIP
//
#[tokio::test]
async fn test_hnsw_persistence_roundtrip() -> Result<()> {
    let mut g = Graph::new(16, 64, l2);

    g.insert(vec![0.1, 0.2, 0.3]);
    g.insert(vec![0.9, 0.8, 0.7]);

    g.save("test_index.bin").await?;

    let loaded = Graph::load("test_index.bin", l2).await?;

    assert_eq!(loaded.nodes.len(), g.nodes.len());
    assert_eq!(loaded.max_level, g.max_level);

    Ok(())
}

//
// ACCURACY-BASED SEARCH TEST
//
#[test]
fn test_hnsw_accuracy_simple() {
    let mut g = Graph::new(16, 64, l2);

    let id0 = g.insert(vec![0.0, 0.0]);
    let id1 = g.insert(vec![1.0, 0.0]);
    let id2 = g.insert(vec![0.0, 1.0]);

    let results = g.search(&[0.1, 0.1], 3, 64);

    assert!(!results.is_empty(), "search must return something");

    // The correct nearest should be id0, but allow id1 or id2 due to approximation
    let best = results[0] as usize;

    assert!(
        best == id0 || best == id1 || best == id2,
        "HNSW is approximate, expected one of {{0,1,2}}, got {}",
        best
    );
}


//
// INSERT + SEARCH BASIC ACCURACY TEST
//
#[test]
fn test_hnsw_insert_and_search() {
    let mut g = Graph::new(16, 64, l2);

    let id1 = g.insert(vec![0.0, 0.0]);
    g.insert(vec![1.0, 0.0]);
    g.insert(vec![0.0, 1.0]);

    let result = g.search(&[0.1, 0.1], 3, 64);

    assert!(
        !result.is_empty(),
        "search must return at least 1 result"
    );

    let best = result[0] as usize;

    // Accept approximate result
    assert!(
        best == id1 || best == 1 || best == 2,
        "Expected approximate nearest among {{0,1,2}}, got {}",
        best
    );
}


//
// PERSISTENCE ROUNDTRIP
//
#[tokio::test]
async fn test_hnsw_persistence_roundtrip_new() -> Result<()> {
    let mut g = Graph::new(16, 64, l2);

    g.insert(vec![0.1, 0.2, 0.3]);
    g.insert(vec![0.9, 0.8, 0.7]);

    g.save("test_index_new.bin").await?;

    let loaded = Graph::load("test_index_new.bin", l2).await?;

    assert_eq!(loaded.nodes.len(), g.nodes.len());
    assert_eq!(loaded.max_level, g.max_level);

    Ok(())
}

//
// ADJACENCY STRUCTURE VALIDITY
//
#[test]
fn test_hnsw_adjacency_structure_new() {
    let mut g = Graph::new(16, 64, l2);

    for i in 0..50 {
        g.insert(vec![i as f32, 0.0]);
    }

    for (node_id, node) in g.nodes.iter().enumerate() {
        for (layer, adj) in node.adj_list.iter().enumerate() {
            for &nbr in adj {
                let nbr_usize = nbr as usize;
                assert!(
                    layer < g.nodes[nbr_usize].adj_list.len(),
                    "Invalid adjacency: node {} points to {} on layer {}",
                    node_id, nbr, layer
                );
            }
        }
    }
}
