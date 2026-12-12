fn main() -> Result<(), Box<dyn std::error::Error>> {
    cascade_frontier::run(cascade_frontier::Arm::Next(
        cascade_next::Coordinates::LocalQuadratic,
    ))
}
