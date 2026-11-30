//! Particle data generation and loading

use anyhow::{Context, Result};
use glam::Vec3;
use rand::{Rng, SeedableRng};
use rand_distr::Distribution;
use std::path::Path;

use super::{SimSourceConfig, SimSourceGeometry};
use crate::units::proton_momentum_per_mass_from_mev;

/// Particle state for GPU.
///
/// Layout is shared with `shaders/boris.comp` and must match std430 byte-for-byte.
/// Current layout (48 bytes):
///   offset  0: position[3]           (12 B)
///   offset 12: step_count            ( 4 B)
///   offset 16: velocity[3]           (12 B)
///   offset 28: is_active             ( 4 B)
///   offset 32: original_id           ( 4 B)  -- pre-sort input index (stable per-proton id)
///   offset 36: _pad[3]               (12 B)  -- std430 rounds struct size to vec3 alignment (16 B)
///
/// The trailing pad exists because std430 rounds struct size up to the largest
/// member alignment (vec3 → 16 B).  Without it the GLSL struct would be 48 B
/// and the Rust struct 40 B, leading to desynced array indexing on the GPU.
///
/// `original_id` is always present; the shader uses it to address the tracked
/// output SSBO when tracked mode is on, and it keeps hit-record IDs stable even
/// after Morton reordering.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Particle {
    pub position: [f32; 3],
    pub step_count: u32,      // cumulative steps taken (used by shader for max_steps check)
    pub velocity: [f32; 3],  // u = γv (specific relativistic momentum) [m/s]
    pub is_active: u32,       // 1 = active, 0 = hit detector or exited domain
    pub original_id: u32,     // pre-sort input index (preserved through Morton sort)
    pub _pad: [u32; 3],       // std430 struct-stride alignment to 48 B (vec3 member → 16 B align)
}

/// Particle data on CPU
pub struct ParticleData {
    pub particles: Vec<Particle>,
    pub count: u32,
}

impl ParticleData {
    /// Generate particles from source configuration.
    /// The geometry's `center_m` must be resolved before calling (see main.rs).
    pub fn generate(config: &SimSourceConfig) -> Result<Self> {
        let n = config.n_particles as usize;

        // Seeded RNG for all sampling (energy, position, angle) — ensures reproducibility.
        let mut rng: rand::rngs::StdRng = match config.seed {
            Some(s) => rand::rngs::StdRng::seed_from_u64(s),
            None    => rand::rngs::StdRng::from_entropy(),
        };

        // Build energy spectrum. Priority: exponential > gaussian > mono.
        let energy_spec = if let Some(temp) = config.temperature_mev {
            let cutoff = config.cutoff_mev.unwrap_or(100.0 * temp);
            EnergySpec::Exponential { temperature_mev: temp, cutoff_mev: cutoff }
        } else if config.energy_spread_percent > 0.0 {
            let sigma = config.particle_energy_mev * config.energy_spread_percent / 100.0;
            let dist = rand_distr::Normal::new(config.particle_energy_mev, sigma)
                .map_err(|e| anyhow::anyhow!("Invalid Gaussian energy distribution: {}", e))?;
            EnergySpec::Gaussian(dist)
        } else {
            EnergySpec::Mono
        };

        // Store u = γv (specific relativistic momentum), not v.
        let mono_u = proton_momentum_per_mass_from_mev(config.particle_energy_mev) as f32;

        let mut particles = Vec::with_capacity(n);

        match &config.geometry {
            SimSourceGeometry::ParallelBeam { center_m, direction, radius_m, angular_spread_rad } => {
                let center = Vec3::from(
                    center_m.context("Beam center not resolved — ensure load_simulation() runs before generate()")?
                );
                let dir    = Vec3::from(*direction).normalize();
                let radius = *radius_m as f32;
                let spread = *angular_spread_rad;

                let perp1 = if dir.z.abs() < 0.9 {
                    dir.cross(Vec3::Z).normalize()
                } else {
                    dir.cross(Vec3::X).normalize()
                };
                let perp2 = dir.cross(perp1);

                let cos_spread = spread.cos();

                for i in 0..n {
                    let spd = sample_u(&energy_spec, &mut rng, mono_u);
                    // Position: uniform disk
                    let phi = rng.gen::<f32>() * std::f32::consts::TAU;
                    let r   = radius * rng.gen::<f32>().sqrt();
                    let pos = center + perp1 * r * phi.cos() + perp2 * r * phi.sin();

                    // Direction: uniform solid-angle cone of half-angle spread.
                    // When spread == 0, cos_psi == 1 and sin_psi == 0, reducing to dir.
                    let vel = if spread > 0.0 {
                        let az      = rng.gen::<f32>() * std::f32::consts::TAU;
                        let cos_psi = 1.0 - rng.gen::<f32>() * (1.0 - cos_spread);
                        let sin_psi = (1.0 - cos_psi * cos_psi).max(0.0).sqrt();
                        let v_dir   = dir * cos_psi
                            + perp1 * sin_psi * az.cos()
                            + perp2 * sin_psi * az.sin();
                        v_dir * spd
                    } else {
                        dir * spd
                    };

                    particles.push(Particle {
                        position:  pos.to_array(),
                        step_count: 0,
                        velocity:  vel.to_array(),
                        is_active: 1,
                        original_id: i as u32,
                        _pad: [0; 3],
                    });
                }
            }

            SimSourceGeometry::Pencil { position_m, direction } => {
                let pos = Vec3::from(*position_m);
                let dir = Vec3::from(*direction).normalize();
                for i in 0..n {
                    let spd = sample_u(&energy_spec, &mut rng, mono_u);
                    particles.push(Particle {
                        position:  pos.to_array(),
                        step_count: 0,
                        velocity:  (dir * spd).to_array(),
                        is_active: 1,
                        original_id: i as u32,
                        _pad: [0; 3],
                    });
                }
            }

            SimSourceGeometry::Disk { center_m, direction, radius_m, half_angle_rad } => {
                let center   = Vec3::from(*center_m);
                let dir      = Vec3::from(*direction).normalize();
                let radius   = *radius_m;
                let half     = *half_angle_rad;
                let cos_half = half.cos();

                let perp1 = if dir.z.abs() < 0.9 {
                    dir.cross(Vec3::Z).normalize()
                } else {
                    dir.cross(Vec3::X).normalize()
                };
                let perp2 = dir.cross(perp1);

                for i in 0..n {
                    let spd = sample_u(&energy_spec, &mut rng, mono_u);
                    // Position: uniform disk in the plane perpendicular to dir.
                    let phi = rng.gen::<f32>() * std::f32::consts::TAU;
                    let r   = radius * rng.gen::<f32>().sqrt();
                    let pos = center + perp1 * r * phi.cos() + perp2 * r * phi.sin();

                    // Direction: uniform solid-angle cone.
                    let az      = rng.gen::<f32>() * std::f32::consts::TAU;
                    let cos_psi = if half > 0.0 {
                        1.0 - rng.gen::<f32>() * (1.0 - cos_half)
                    } else {
                        1.0
                    };
                    let sin_psi = (1.0 - cos_psi * cos_psi).max(0.0).sqrt();
                    let v_dir   = dir * cos_psi
                        + perp1 * sin_psi * az.cos()
                        + perp2 * sin_psi * az.sin();

                    particles.push(Particle {
                        position:  pos.to_array(),
                        step_count: 0,
                        velocity:  (v_dir * spd).to_array(),
                        is_active: 1,
                        original_id: i as u32,
                        _pad: [0; 3],
                    });
                }
            }

            SimSourceGeometry::Point { position_m, direction, half_angle_rad } => {
                let pos  = Vec3::from(*position_m);
                let dir  = Vec3::from(*direction).normalize();
                let half = *half_angle_rad;
                let cos_half = half.cos();

                let perp1 = if dir.z.abs() < 0.9 {
                    dir.cross(Vec3::Z).normalize()
                } else {
                    dir.cross(Vec3::X).normalize()
                };
                let perp2 = dir.cross(perp1);

                for i in 0..n {
                    let spd = sample_u(&energy_spec, &mut rng, mono_u);
                    let az      = rng.gen::<f32>() * std::f32::consts::TAU;
                    let cos_psi = if half > 0.0 {
                        1.0 - rng.gen::<f32>() * (1.0 - cos_half)
                    } else {
                        1.0
                    };
                    let sin_psi = (1.0 - cos_psi * cos_psi).max(0.0).sqrt();
                    let v_dir   = dir * cos_psi
                        + perp1 * sin_psi * az.cos()
                        + perp2 * sin_psi * az.sin();
                    particles.push(Particle {
                        position:  pos.to_array(),
                        step_count: 0,
                        velocity:  (v_dir * spd).to_array(),
                        is_active: 1,
                        original_id: i as u32,
                        _pad: [0; 3],
                    });
                }
            }
        }

        if !particles.is_empty() {
            sort_particles_by_morton(&mut particles);
            log::info!("Sorted {} particles by Morton code for cache locality", particles.len());
        }

        if !particles.is_empty() {
            log::info!("Particle sanity check:");
            for i in [0, 1, 2, particles.len() / 2, particles.len() - 1] {
                if i < particles.len() {
                    let p = &particles[i];
                    let u_mag = (p.velocity[0].powi(2) + p.velocity[1].powi(2) + p.velocity[2].powi(2)).sqrt();
                    log::info!(
                        "  [{}] pos=({:.4}, {:.4}, {:.4}) |u|={:.3e} m/s",
                        i, p.position[0], p.position[1], p.position[2], u_mag
                    );
                }
            }
        }

        Ok(Self { count: particles.len() as u32, particles })
    }

    pub fn size_bytes(&self) -> usize {
        self.particles.len() * std::mem::size_of::<Particle>()
    }

    /// Load particles from a `particles.bin` file (tracked-mode input).
    ///
    /// Binary format (little-endian):
    ///   Header (24 bytes):
    ///     magic:        [u8; 8] = b"PRADPART"
    ///     version:      u32     = 1
    ///     n_particles:  u32
    ///     reserved:     [u8; 8] = zeros
    ///   Records (28 bytes each, n_particles of them):
    ///     position_m:   [f32; 3]
    ///     direction:    [f32; 3]   (unit vector; caller-normalized)
    ///     energy_MeV:   f32
    ///
    /// Each particle gets `original_id = input index`, `step_count = 0`,
    /// `is_active = 1`. Direction × |u|(energy) → velocity (u = γv).
    /// Particles are then Morton-sorted for cache locality, same as `generate()`.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .with_context(|| format!("Failed to read particles file: {:?}", path))?;

        if bytes.len() < 24 {
            anyhow::bail!("particles file too short ({} bytes, need ≥24 for header)", bytes.len());
        }

        let magic = &bytes[0..8];
        if magic != b"PRADPART" {
            anyhow::bail!(
                "particles file bad magic: expected b\"PRADPART\", got {:?}",
                std::str::from_utf8(magic).unwrap_or("<non-utf8>")
            );
        }

        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != 1 {
            anyhow::bail!("particles file unsupported version: {}", version);
        }

        let n = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        // bytes 16..24 reserved (ignored)

        const REC: usize = 28; // 3*4 pos + 3*4 dir + 4 energy
        let expected = 24 + n * REC;
        if bytes.len() != expected {
            anyhow::bail!(
                "particles file size mismatch: header says n={} (expect {} bytes), got {} bytes",
                n, expected, bytes.len()
            );
        }

        let mut particles = Vec::with_capacity(n);
        for i in 0..n {
            let off = 24 + i * REC;
            let r = |o: usize| f32::from_le_bytes([
                bytes[off + o], bytes[off + o + 1], bytes[off + o + 2], bytes[off + o + 3],
            ]);
            let pos = [r(0),  r(4),  r(8)];
            let dir = Vec3::new(r(12), r(16), r(20));
            let dir = if dir.length_squared() > 0.0 { dir.normalize() } else { Vec3::new(1.0, 0.0, 0.0) };
            let e_mev = r(24) as f64;

            // u = γv [m/s]
            let u_mag = proton_momentum_per_mass_from_mev(e_mev) as f32;
            let vel = (dir * u_mag).to_array();

            particles.push(Particle {
                position: pos,
                step_count: 0,
                velocity: vel,
                is_active: 1,
                original_id: i as u32,
                _pad: [0; 3],
            });
        }

        if !particles.is_empty() {
            sort_particles_by_morton(&mut particles);
            log::info!(
                "Sorted {} tracked particles by Morton code for cache locality",
                particles.len()
            );
        }

        if !particles.is_empty() {
            log::info!("Tracked-particle sanity check:");
            for i in [0, 1, 2, particles.len() / 2, particles.len() - 1] {
                if i < particles.len() {
                    let p = &particles[i];
                    let u_mag = (p.velocity[0].powi(2)
                        + p.velocity[1].powi(2)
                        + p.velocity[2].powi(2)).sqrt();
                    log::info!(
                        "  [{}] original_id={} pos=({:.4}, {:.4}, {:.4}) |u|={:.3e} m/s",
                        i, p.original_id,
                        p.position[0], p.position[1], p.position[2], u_mag
                    );
                }
            }
        }

        Ok(Self { count: particles.len() as u32, particles })
    }
}

/// Energy spectrum for particle initialisation.
enum EnergySpec {
    /// All particles share one energy.
    Mono,
    /// Gaussian spread: σ = mean × spread_percent/100.
    Gaussian(rand_distr::Normal<f64>),
    /// Exponential (TNSA-like): dN/dE ∝ exp(−E/T), hard cutoff at cutoff_mev.
    Exponential { temperature_mev: f64, cutoff_mev: f64 },
}

/// Sample |u| = γv [m/s] for one particle.
fn sample_u(
    spec: &EnergySpec,
    rng: &mut rand::rngs::StdRng,
    mono_u: f32,
) -> f32 {
    let e_mev = match spec {
        EnergySpec::Mono => return mono_u,
        EnergySpec::Gaussian(dist) => loop {
            let e = dist.sample(rng);
            if e > 0.0 { break e; }
        },
        EnergySpec::Exponential { temperature_mev: t, cutoff_mev: e_cut } => {
            // Inverse-CDF sampling: F(E) = (1 − exp(−E/T)) / (1 − exp(−E_cut/T))
            let u: f64 = rng.gen();
            let exp_cut = (-e_cut / t).exp();
            let e = -t * (1.0 - u * (1.0 - exp_cut)).ln();
            e.min(*e_cut)  // clamp against floating-point overshoot
        }
    };
    proton_momentum_per_mass_from_mev(e_mev) as f32
}

fn sort_particles_by_morton(particles: &mut [Particle]) {
    if particles.is_empty() { return; }

    let mut min = [f32::MAX; 3];
    let mut max = [f32::MIN; 3];
    for p in particles.iter() {
        for i in 0..3 {
            min[i] = min[i].min(p.position[i]);
            max[i] = max[i].max(p.position[i]);
        }
    }

    let range = [
        (max[0] - min[0]).max(1e-6),
        (max[1] - min[1]).max(1e-6),
        (max[2] - min[2]).max(1e-6),
    ];

    let mut indexed: Vec<(u32, usize)> = particles
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let x = (((p.position[0] - min[0]) / range[0]) * 1023.0) as u32;
            let y = (((p.position[1] - min[1]) / range[1]) * 1023.0) as u32;
            let z = (((p.position[2] - min[2]) / range[2]) * 1023.0) as u32;
            (morton_encode(x, y, z), i)
        })
        .collect();

    indexed.sort_unstable_by_key(|(morton, _)| *morton);

    let original: Vec<Particle> = particles.to_vec();
    for (new_idx, (_, old_idx)) in indexed.iter().enumerate() {
        particles[new_idx] = original[*old_idx];
    }
}

fn morton_encode(x: u32, y: u32, z: u32) -> u32 {
    spread_bits(x) | (spread_bits(y) << 1) | (spread_bits(z) << 2)
}

fn spread_bits(mut x: u32) -> u32 {
    x = x & 0x3FF;
    x = (x | (x << 16)) & 0x030000FF;
    x = (x | (x << 8))  & 0x0300F00F;
    x = (x | (x << 4))  & 0x030C30C3;
    x = (x | (x << 2))  & 0x09249249;
    x
}
