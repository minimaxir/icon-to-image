//! Command-line interface for icon-to-image.
//!
//! Renders Font Awesome icons to PNG or WebP image files.

use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

use icon_to_image::{Color, IconRenderer, RenderConfig, save_to_file};

/// Render Font Awesome icons to image files.
#[derive(Parser)]
#[command(name = "icon-to-image")]
#[command(author, version, about, long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Icon name (e.g., 'heart', 'github', 'star')
    #[arg(value_name = "ICON")]
    icon: Option<String>,

    /// Output file path (e.g., 'icon.png' or 'icon.webp'). Defaults to 'output.png'.
    #[arg(value_name = "OUTPUT", default_value = "output.png")]
    output: PathBuf,

    /// Icon color as hex (e.g., '#FF0000' or 'FF0000')
    #[arg(short = 'c', long, default_value = "#000000")]
    color: String,

    /// Background color as hex, or 'transparent'
    #[arg(short = 'b', long, default_value = "#FFFFFF")]
    background: String,

    /// Canvas size in pixels
    #[arg(short = 's', long, default_value = "512")]
    size: u32,

    /// Icon size in pixels (default: 95% of canvas size)
    #[arg(long)]
    icon_size: Option<u32>,

    /// Supersampling factor for antialiasing (1, 2, or 4)
    #[arg(long, default_value = "2", value_parser = clap::value_parser!(u32).range(1..=4))]
    supersample: u32,

    /// Rotation angle in degrees (positive = clockwise, negative = counter-clockwise)
    #[arg(short = 'r', long, visible_alias = "rotation", default_value = "0")]
    rotate: f64,
}

#[derive(Subcommand)]
enum Commands {
    /// List all available icon names
    List,
    /// Search for icons matching a pattern
    Search {
        /// Pattern to search for
        pattern: String,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    // Initialize renderer using embedded assets
    let renderer = match IconRenderer::new() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Error initializing renderer: {e}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(command) = &cli.command {
        return match print_icons(command, renderer.list_icons()) {
            // The reader, e.g. `head`, does not need the rest of the output.
            Err(e) if e.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("Error writing output: {e}");
                ExitCode::FAILURE
            }
            Ok(()) => ExitCode::SUCCESS,
        };
    }

    // Validate required arguments for rendering
    let icon = match &cli.icon {
        Some(i) => i,
        None => {
            eprintln!("Error: ICON argument is required for rendering");
            eprintln!("Usage: icon-to-image <ICON> <OUTPUT> [OPTIONS]");
            eprintln!("       icon-to-image list");
            eprintln!("       icon-to-image search <PATTERN>");
            return ExitCode::FAILURE;
        }
    };

    let output = &cli.output;

    // Check if icon exists
    if !renderer.has_icon(icon) {
        eprintln!("Error: Icon '{icon}' not found");

        // Suggest similar icons
        let icons = renderer.list_icons();
        let icon_lower = icon.to_lowercase();
        let suggestions: Vec<_> = icons
            .into_iter()
            .filter(|name| name.to_lowercase().contains(&icon_lower))
            .take(5)
            .collect();

        if !suggestions.is_empty() {
            eprintln!("Did you mean: {}?", suggestions.join(", "));
        }
        return ExitCode::FAILURE;
    }

    // Parse colors
    let icon_color = match Color::from_hex(&cli.color) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error: Invalid icon color '{}': {}", cli.color, e);
            return ExitCode::FAILURE;
        }
    };

    let background_color = if cli.background.to_lowercase() == "transparent" {
        Color::transparent()
    } else {
        match Color::from_hex(&cli.background) {
            Ok(c) => c,
            Err(e) => {
                eprintln!(
                    "Error: Invalid background color '{}': {}",
                    cli.background, e
                );
                return ExitCode::FAILURE;
            }
        }
    };

    // Calculate icon size (default: 95% of canvas)
    let icon_size = cli.icon_size.unwrap_or(((cli.size as f64) * 0.95) as u32);

    // Build render config
    let config = RenderConfig {
        canvas_width: cli.size,
        canvas_height: cli.size,
        icon_size,
        supersample_factor: cli.supersample,
        icon_color,
        background_color,
        rotate: cli.rotate,
        ..Default::default()
    };

    // Render the icon
    let (width, height, pixels) = match renderer.render(icon, &config) {
        Ok(result) => result,
        Err(e) => {
            eprintln!("Error rendering icon: {e}");
            return ExitCode::FAILURE;
        }
    };

    if let Err(e) = save_to_file(&pixels, width, height, output) {
        eprintln!("Error saving image: {e}");
        return ExitCode::FAILURE;
    }

    println!("Saved {} to {}", icon, output.display());
    ExitCode::SUCCESS
}

/// Print the icon names selected by a subcommand in alphabetical order.
fn print_icons(command: &Commands, mut icons: Vec<&str>) -> io::Result<()> {
    let mut stdout = BufWriter::new(io::stdout().lock());
    icons.sort_unstable();
    match command {
        Commands::List => {
            writeln!(stdout, "Available icons ({}):\n", icons.len())?;
            let column_width = icons.iter().map(|name| name.len()).max().unwrap_or(0) + 2;
            for row in icons.chunks((80 / column_width).max(1)) {
                for name in row {
                    write!(stdout, "{name:column_width$}")?;
                }
                writeln!(stdout)?;
            }
        }
        Commands::Search { pattern } => {
            let pattern_lower = pattern.to_lowercase();
            icons.retain(|name| name.contains(&pattern_lower));
            if icons.is_empty() {
                writeln!(stdout, "No icons found matching '{pattern}'")?;
            } else {
                writeln!(stdout, "Icons matching '{pattern}' ({}):\n", icons.len())?;
                for name in icons {
                    writeln!(stdout, "  {name}")?;
                }
            }
        }
    }
    stdout.flush()
}
