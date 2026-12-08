//! Native Low Poly Earth viewer built with winit and wgpu.

#![recursion_limit = "256"]

pub mod admission;
pub mod aerial_lut;
pub mod app;
pub mod atlas;
mod benchmark_drone;
pub mod camera;
pub mod capture;
mod cloud_shadows;
pub mod egui_input;
pub mod foliage_atlas;
pub mod gfx;
pub mod ground_cover;
pub mod hiz_cull;
pub mod host;
pub mod image_contract;
pub mod input;
pub mod landscape_textures;
mod launch_wordmark;
mod local_time;
pub mod location;
pub mod location_title;
mod lod_selection;
mod map;
#[cfg(target_os = "macos")]
pub mod native_menu;
pub mod platform_paths;
pub mod player;
pub mod prepared_render;
pub mod privacy;
pub mod replay;
pub mod replay_measurement;
pub mod residency;
pub mod rollout;
pub mod sky;
mod sky_environment;
pub mod solar;
pub mod streaming;
pub mod telemetry;
pub mod terrain_atlas;
pub mod transition;
pub mod tree_impostor;
pub mod water_prepass;
pub mod water_reflection;
pub mod water_textures;
pub mod weather;
mod world_aa;

pub mod chunk_cache;
#[cfg(not(target_arch = "wasm32"))]
mod indexed_chunk_store;
#[cfg(target_arch = "wasm32")]
#[path = "indexed_chunk_store_web.rs"]
mod indexed_chunk_store;
#[cfg(not(target_arch = "wasm32"))]
pub mod screenshot;
pub mod settings;
pub mod sources;
#[cfg(not(target_arch = "wasm32"))]
pub mod staging;
pub mod ui;
mod vehicle_effects;
pub mod vehicles;
