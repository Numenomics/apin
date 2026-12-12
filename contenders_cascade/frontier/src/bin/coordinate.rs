fn main() -> Result<(), Box<dyn std::error::Error>> {
    cascade_frontier::run(cascade_frontier::Arm::Slices(
        cascade_next::SliceSearch::Coordinate,
    ))
}
