use miurst::hnsw::{Graph, Inserter, l2};
use anyhow::Result;

//
// BASIC SANITY TEST: insert many nodes without panic
//
#[test]
fn test_insert_many_no_panic() {
    let mut g = Graph::new(8, 32, l2);
    let mut ins = Inserter::new(200);

    for i in 0..200 {
        ins.insert(&mut g, vec![i as f32, i as f32]);
    }

    assert_eq!(g.nodes.len(), 200);
}

//
// LAYER INVARIANT
//
#[test]
fn test_layer_invariant() {
    let mut g = Graph::new(8, 32, l2);
    let mut ins = Inserter::new(100);

    for i in 0..100 {
        ins.insert(&mut g, vec![i as f32, (100 - i) as f32]);
    }

    for (id, node) in g.nodes.iter().enumerate() {
        for (layer, neighs) in node.adj_list.iter().enumerate() {
            for &nbr in neighs {
                let nbr = nbr as usize;
                assert!(
                    layer < g.nodes[nbr].adj_list.len(),
                    "Invalid adjacency: node {} layer {} points to {}",
                    id, layer, nbr,
                );
            }
        }
    }
}

//
// SEARCH RETURNS RESULT
//
#[test]
fn test_search_returns_nonempty() {
    let mut g = Graph::new(8, 32, l2);
    let mut ins = Inserter::new(50);

    for i in 0..50 {
        ins.insert(&mut g, vec![i as f32, 0.0]);
    }

    let r = g.search(&[10.0, 0.0], 5, 32);
    assert!(!r.is_empty());
}

//
// EF IMPROVES ACCURACY PROBABILISTICALLY
//
#[test]
fn test_ef_improves_accuracy_probabilistic() {
    let mut g = Graph::new(16, 32, l2);
    let mut ins = Inserter::new(200);

    for i in 0..50 {
        ins.insert(&mut g, vec![i as f32, 0.0]);          // cluster A
        ins.insert(&mut g, vec![100.0 + i as f32, 0.0]);  // cluster B
    }

    let query = vec![2.0, 0.0];

    let r_small = g.search(&query, 1, 4);
    let r_big = g.search(&query, 1, 64);

    let d_small = l2(&query, &g.nodes[r_small[0] as usize].embedding);
    let d_big = l2(&query, &g.nodes[r_big[0] as usize].embedding);

    assert!(d_big <= d_small + 1e-6);
}

//
// L2 DISTANCE TESTS
//
#[test]
fn test_distance_l2() {
    assert!((l2(&[0.0, 0.0], &[3.0, 4.0]) - 25.0).abs() < 1e-6);
}

#[test]
fn test_distance_identical() {
    assert_eq!(l2(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
}

//
// SAMPLE LEVEL NO PANIC
//
#[test]
fn test_sample_level_no_panic() {
    let g = Graph::new(8, 32, l2);
    for _ in 0..1000 {
        let lvl = g.sample_level();
        assert!(lvl <= 32);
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

    assert!(high < 4000);
}

//
// NODE INITIALIZATION
//
#[test]
fn test_node_initialization() {
    let mut g = Graph::new(8, 32, l2);
    let mut ins = Inserter::new(1);

    let id = ins.insert(&mut g, vec![0.0, 0.0]);
    assert_eq!(g.nodes[id].embedding, vec![0.0, 0.0]);
}

//
// INSERT SINGLE NODE
//
#[test]
fn test_insert_single() {
    let mut g = Graph::new(8, 32, l2);
    let mut ins = Inserter::new(1);

    let id = ins.insert(&mut g, vec![1.0, 2.0]);
    assert_eq!(id, 0);
    assert_eq!(g.enter_point, Some(0));
}

//
// DUPLICATE INSERTS
//
#[test]
fn test_insert_duplicate_vectors() {
    let mut g = Graph::new(8, 32, l2);
    let mut ins = Inserter::new(3);

    let a = ins.insert(&mut g, vec![1.0, 1.0]);
    let b = ins.insert(&mut g, vec![1.0, 1.0]);
    let c = ins.insert(&mut g, vec![1.0, 1.0]);

    assert_eq!(g.nodes.len(), 3);

    assert!(!g.nodes[a].adj_list[0].is_empty());
    assert!(!g.nodes[b].adj_list[0].is_empty());
    assert!(!g.nodes[c].adj_list[0].is_empty());
}

//
// LINE INSERTION
//
#[test]
fn test_insert_line_distribution() {
    let mut g = Graph::new(8, 32, l2);
    let mut ins = Inserter::new(100);

    for i in 0..100 {
        ins.insert(&mut g, vec![i as f32, 0.0]);
    }

    assert_eq!(g.nodes.len(), 100);
}

//
// BASIC SEARCH
//
#[test]
fn test_search_nonempty() {
    let mut g = Graph::new(8, 32, l2);
    let mut ins = Inserter::new(50);

    for i in 0..50 {
        ins.insert(&mut g, vec![i as f32, 0.0]);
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
    let mut ins = Inserter::new(100);

    for i in 0..100 {
        ins.insert(&mut g, vec![i as f32, 0.0]);
    }

    let q = vec![12.0, 0.0];

    let r_small = g.search(&q, 1, 4);
    let r_big = g.search(&q, 1, 64);

    let d_small = l2(&q, &g.nodes[r_small[0] as usize].embedding);
    let d_big = l2(&q, &g.nodes[r_big[0] as usize].embedding);

    assert!(d_big <= d_small + 1e-6);
}

//
// STRESS TEST
//
#[test]
fn test_massive_insert_and_search_no_panic() {
    let mut g = Graph::new(16, 64, l2);
    let mut ins = Inserter::new(2000);

    for i in 0..2000 {
        ins.insert(&mut g, vec![(i % 300) as f32, (i / 3) as f32]);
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
    let mut ins = Inserter::new(2);

    ins.insert(&mut g, vec![0.1, 0.2, 0.3]);
    ins.insert(&mut g, vec![0.9, 0.8, 0.7]);

    g.save("test_index.bin").await?;
    let loaded = Graph::load("test_index.bin", l2).await?;

    assert_eq!(loaded.nodes.len(), g.nodes.len());
    assert_eq!(loaded.max_level, g.max_level);

    Ok(())
}

//
// ADJACENCY VALIDITY
//
#[test]
fn test_hnsw_adjacency_structure_new() {
    let mut g = Graph::new(16, 64, l2);
    let mut ins = Inserter::new(50);

    for i in 0..50 {
        ins.insert(&mut g, vec![i as f32, 0.0]);
    }

    for (node_id, node) in g.nodes.iter().enumerate() {
        for (layer, adj) in node.adj_list.iter().enumerate() {
            for &nbr in adj {
                let nbr_usize = nbr as usize;
                assert!(
                    layer < g.nodes[nbr_usize].adj_list.len(),
                    "Invalid adjacency: node {} -> {} on layer {}",
                    node_id, nbr_usize, layer
                );
            }
        }
    }
}
