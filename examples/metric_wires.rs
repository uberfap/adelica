use tensor_geometry::metric_wires::{
    FiniteMetric, MetricWire, MetricWireLimits, MetricWireNetwork,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // All distances are path lengths on unit-edge stars. Moving the hub
    // from site 0 to site 1 changes the metric, not the wire endpoints.
    let first = [0, 1, 1, 1, 1, 0, 2, 2, 1, 2, 0, 2, 1, 2, 2, 0];
    let second = [0, 1, 2, 2, 1, 0, 1, 1, 2, 1, 0, 2, 2, 1, 2, 0];
    let limits = MetricWireLimits::default();
    let before = FiniteMetric::from_row_major(4, &first, limits)?;
    let after = FiniteMetric::from_row_major(4, &second, limits)?;
    let wires = [
        MetricWire {
            sites: [0, 1],
            bits: 2,
        },
        MetricWire {
            sites: [1, 2],
            bits: 3,
        },
        MetricWire {
            sites: [0, 3],
            bits: 1,
        },
    ];
    let network = MetricWireNetwork::new(4, &wires, limits)?;
    let comparison = network.compare(&before, &after)?;
    println!(
        "Cost: {} -> {} bit-ticks ({} increase, {} decrease across wires)",
        comparison.before_bit_ticks,
        comparison.after_bit_ticks,
        comparison.increases_bit_ticks,
        comparison.decreases_bit_ticks
    );

    let cut = network.cut(&before, &[false, true, false, false])?;
    println!(
        "Cut at site 1: rank 2^{}; nearest pair {:?}, distance {}",
        cut.rank_bits, cut.nearest_pair.sites, cut.nearest_pair.distance_ticks
    );
    Ok(())
}
