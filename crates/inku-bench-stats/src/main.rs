//! `inku-bench-stats [base] new`: compare the numbers of benchmark runs that are already there

fn main() -> std::process::ExitCode {
    let sides: Vec<String> = std::env::args().skip(1).collect();
    let sides: Vec<&str> = sides.iter().map(String::as_str).collect();
    inku_bench_stats::run(&sides, None).into()
}
