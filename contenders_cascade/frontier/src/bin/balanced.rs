fn main() -> Result<(), Box<dyn std::error::Error>> {
    cascade_frontier::run(cascade_frontier::Arm::Scatter(
        cascade_next::Scatter::Balanced,
    ))
}
