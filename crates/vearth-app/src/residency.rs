//! Byte-budgeted GPU residency and explicit short-lived leases.

use std::collections::{HashMap, HashSet};
use vearth_core::cell::CellId;
use vearth_core::cell_key::CellKey;

/// Eviction begins above the hard budget and trims unleased residents toward
/// the low budget, so turning back toward recent terrain skips a reload.
pub const DEFAULT_GPU_HARD_BYTES: usize = 1024 * 1024 * 1024;
pub const DEFAULT_GPU_LOW_BYTES: usize = 920 * 1024 * 1024;
pub const DEFAULT_EVICT_BYTES_PER_FRAME: usize = 8 * 1024 * 1024;
pub const DEFAULT_EVICT_CELLS_PER_FRAME: usize = 64;
/// Upper per-frame eviction limits under memory pressure (`resident_bytes >= hard_bytes`),
/// closing the asymmetry against the 64 MiB/frame upload budget in dense cities.
pub const MAX_PRESSURE_EVICT_BYTES_PER_FRAME: usize = 48 * 1024 * 1024;
pub const MAX_PRESSURE_EVICT_CELLS_PER_FRAME: usize = 256;
/// Minimum `hard_bytes` for automatic pressure scaling inside `eviction_plan`;
/// smaller synthetic test budgets retain their exact caller-specified caps.
const PRESSURE_SCALE_MIN_HARD_BYTES: usize = 256 * 1024 * 1024;

/// Horizon-ring hysteresis lease duration (~3 s at 60 Hz) so distant visible
/// rings do not churn on small camera pans.
pub const HORIZON_RING_LEASE_FRAMES: u64 = 180;
/// Coarse global coverage (L0..=L7) is permanently pinned, independently of leases.
pub const PINNED_COARSE_LEVEL: u8 = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseKind {
    Presented,
    Transition,
    RequiredAncestor,
    Guard,
    HorizonRing,
    Predicted,
    Destination,
}

#[derive(Clone, Copy, Debug)]
struct Lease {
    kind: LeaseKind,
    until_frame: u64,
}

#[derive(Default)]
pub struct LeaseBook {
    leases: HashMap<CellKey, Lease>,
    // A lower bound on the earliest deadline. Renewal may leave it stale,
    // causing one extra scan, but can never postpone expiry.
    earliest_deadline: Option<u64>,
    registered: HashSet<CellKey>,
    evictable: HashSet<CellKey>,
    protected_eviction_attempts: u64,
    #[cfg(test)]
    expiry_scans: usize,
}

impl LeaseBook {
    /// Extend, never shorten, a cell lease.
    pub fn protect(&mut self, cell: CellId, kind: LeaseKind, until_frame: u64) {
        let key = CellKey::from(cell);
        self.evictable.remove(&key);
        let lease = self
            .leases
            .entry(key)
            .and_modify(|lease| {
                if until_frame >= lease.until_frame {
                    lease.until_frame = until_frame;
                    lease.kind = kind;
                }
            })
            .or_insert(Lease { kind, until_frame });
        self.earliest_deadline = Some(
            self.earliest_deadline
                .map_or(lease.until_frame, |earliest| {
                    earliest.min(lease.until_frame)
                }),
        );
    }

    /// Protect a horizon-ring cell with a 180-frame hysteresis lease.
    pub fn protect_horizon_ring(&mut self, cell: CellId, frame: u64) {
        self.protect(
            cell,
            LeaseKind::HorizonRing,
            frame.saturating_add(HORIZON_RING_LEASE_FRAMES),
        );
    }

    /// Mirror a completed resident insertion. Metadata replacement is idempotent;
    /// an existing prefetch or presentation lease survives removal and reinsertion.
    pub fn register_resident(&mut self, cell: CellId, frame: u64) {
        // Coarse global coverage is permanently pinned, independently of leases.
        if cell.level <= PINNED_COARSE_LEVEL {
            return;
        }
        let key = CellKey::from(cell);
        self.registered.insert(key);
        if self.is_protected(cell, frame) {
            self.evictable.remove(&key);
        } else {
            self.evictable.insert(key);
        }
    }

    /// Mirror every resident removal, including removals under legacy policy.
    /// Lease expiry must never resurrect an ID whose GPU allocation was released.
    pub fn unregister_resident(&mut self, cell: CellId) {
        let key = CellKey::from(cell);
        self.registered.remove(&key);
        self.evictable.remove(&key);
    }

    pub fn is_protected(&self, cell: CellId, frame: u64) -> bool {
        self.leases
            .get(&CellKey::from(cell))
            .is_some_and(|lease| lease.until_frame >= frame)
    }

    pub fn kind(&self, cell: CellId, frame: u64) -> Option<LeaseKind> {
        self.leases
            .get(&CellKey::from(cell))
            .filter(|lease| lease.until_frame >= frame)
            .map(|lease| lease.kind)
    }

    pub fn expire(&mut self, frame: u64) {
        if self
            .earliest_deadline
            .is_none_or(|earliest| earliest >= frame)
        {
            return;
        }
        #[cfg(test)]
        {
            self.expiry_scans += 1;
        }
        let mut earliest = None::<u64>;
        self.leases.retain(|key, lease| {
            if lease.until_frame >= frame {
                earliest =
                    Some(earliest.map_or(lease.until_frame, |old| old.min(lease.until_frame)));
                true
            } else {
                if self.registered.contains(key) {
                    self.evictable.insert(*key);
                }
                false
            }
        });
        self.earliest_deadline = earliest;
    }

    pub fn len(&self) -> usize {
        self.leases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.leases.is_empty()
    }

    pub fn protected_eviction_attempts(&self) -> u64 {
        self.protected_eviction_attempts
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ResidentCell {
    pub cell: CellId,
    pub gpu_bytes: usize,
    pub last_used_frame: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct ResidencyBudget {
    pub hard_bytes: usize,
    pub low_bytes: usize,
    pub evict_bytes_per_frame: usize,
}

impl ResidencyBudget {
    /// The default budget, halved where the host reports little memory.
    pub fn for_host() -> Self {
        let budget = Self::default();
        if crate::host::low_memory() {
            ResidencyBudget {
                hard_bytes: budget.hard_bytes / 2,
                low_bytes: budget.low_bytes / 2,
                ..budget
            }
        } else {
            budget
        }
    }

    pub fn validated(self) -> Self {
        let hard = self.hard_bytes.max(1);
        ResidencyBudget {
            hard_bytes: hard,
            low_bytes: self.low_bytes.min(hard),
            evict_bytes_per_frame: self.evict_bytes_per_frame.max(1),
        }
    }

    /// Computes the pressure-adaptive `(max_cells, max_bytes)` eviction budget
    /// for one frame. At or below `low_bytes`, returns the base incremental
    /// limits (`DEFAULT_EVICT_CELLS_PER_FRAME`, `evict_bytes_per_frame`). Above
    /// `low_bytes`, scales smoothly up to `MAX_PRESSURE_EVICT_CELLS_PER_FRAME`
    /// (256 cells) and up to `6x` `evict_bytes_per_frame` (capped at
    /// `MAX_PRESSURE_EVICT_BYTES_PER_FRAME` = 48 MiB unless the base budget
    /// already exceeds it), reaching the full pressure budget at `>= hard_bytes`.
    pub fn effective_evict_budget(&self, resident_bytes: u64) -> (usize, u64) {
        let budget = self.validated();
        let base_cells = DEFAULT_EVICT_CELLS_PER_FRAME;
        let base_bytes = budget.evict_bytes_per_frame as u64;
        let low = budget.low_bytes as u64;
        let hard = budget.hard_bytes as u64;
        if resident_bytes <= low {
            return (base_cells, base_bytes);
        }
        let max_cells = MAX_PRESSURE_EVICT_CELLS_PER_FRAME.max(base_cells);
        let max_bytes = base_bytes
            .saturating_mul(6)
            .min(MAX_PRESSURE_EVICT_BYTES_PER_FRAME as u64)
            .max(base_bytes);
        if resident_bytes >= hard || hard <= low {
            return (max_cells, max_bytes);
        }
        let t = ((resident_bytes - low) as f64 / (hard - low) as f64).clamp(0.0, 1.0);
        let cells = base_cells + ((max_cells - base_cells) as f64 * t).round() as usize;
        let bytes = base_bytes + ((max_bytes - base_bytes) as f64 * t).round() as u64;
        (cells.min(max_cells), bytes.min(max_bytes))
    }

    /// Returns whether a GPU upload should be admitted under current memory
    /// pressure. Cells required for the active cut are always admitted so
    /// coverage never drops a hole; non-cut prefetch/speculative uploads are
    /// throttled once resident memory reaches `hard_bytes`.
    pub fn allows_upload(&self, resident_bytes: u64, required_for_cut: bool) -> bool {
        required_for_cut || resident_bytes < self.validated().hard_bytes as u64
    }
}

impl Default for ResidencyBudget {
    fn default() -> Self {
        ResidencyBudget {
            hard_bytes: DEFAULT_GPU_HARD_BYTES,
            low_bytes: DEFAULT_GPU_LOW_BYTES,
            evict_bytes_per_frame: DEFAULT_EVICT_BYTES_PER_FRAME,
        }
    }
}

/// Select a deterministic, bounded LRU batch from registered, unleased residents.
/// The caller must lease every presentation/transition endpoint before planning
/// and mirror resident membership through [`LeaseBook::register_resident`] and
/// [`LeaseBook::unregister_resident`]. Coarse global coverage is pinned.
/// If protected data alone exceeds the hard budget, the planner reports no
/// victim instead of creating a visible hole.
pub fn eviction_plan(
    resident_count: usize,
    resident_bytes: usize,
    frame: u64,
    leases: &mut LeaseBook,
    budget: ResidencyBudget,
    mut resident: impl FnMut(CellId) -> ResidentCell,
) -> Vec<CellId> {
    let budget = budget.validated();
    leases.expire(frame);
    if resident_bytes <= budget.hard_bytes {
        return Vec::new();
    }
    // This is the same number of protected residents the full scan rejected;
    // no candidate metadata lookup is needed while every resident is protected.
    leases.protected_eviction_attempts += (resident_count - leases.evictable.len()) as u64;
    let candidates = leases
        .evictable
        .iter()
        .map(|key| resident(CellId::from(*key)))
        .collect();
    let (max_cells, max_bytes) = if budget.hard_bytes >= PRESSURE_SCALE_MIN_HARD_BYTES {
        let (cells, bytes) = budget.effective_evict_budget(resident_bytes as u64);
        (cells, bytes.min(usize::MAX as u64) as usize)
    } else {
        (DEFAULT_EVICT_CELLS_PER_FRAME, budget.evict_bytes_per_frame)
    };
    select_victims(
        candidates,
        resident_bytes,
        budget.low_bytes,
        max_cells,
        max_bytes,
    )
}

fn select_victims(
    mut candidates: Vec<ResidentCell>,
    resident_bytes: usize,
    low_bytes: usize,
    max_cells: usize,
    max_bytes: usize,
) -> Vec<CellId> {
    let need_total = resident_bytes.saturating_sub(low_bytes);
    let frame_target = need_total.min(max_bytes);
    let victim_order = |a: &ResidentCell, b: &ResidentCell| {
        a.last_used_frame
            .cmp(&b.last_used_frame)
            .then_with(|| b.gpu_bytes.cmp(&a.gpu_bytes))
            .then_with(|| a.cell.cmp(&b.cell))
    };
    if candidates.len() > max_cells {
        candidates.select_nth_unstable_by(max_cells, victim_order);
        candidates.truncate(max_cells);
    }
    candidates.sort_unstable_by(victim_order);
    let mut freed = 0usize;
    let mut victims = Vec::new();
    for candidate in candidates {
        if freed >= frame_target || victims.len() >= max_cells {
            break;
        }
        freed = freed.saturating_add(candidate.gpu_bytes);
        victims.push(candidate.cell);
    }
    victims
}

#[cfg(test)]
fn reference_eviction_plan(
    residents: impl IntoIterator<Item = ResidentCell>,
    resident_bytes: usize,
    frame: u64,
    leases: &mut LeaseBook,
    presented: &HashSet<CellId>,
    budget: ResidencyBudget,
) -> Vec<CellId> {
    let budget = budget.validated();
    leases.leases.retain(|_, lease| lease.until_frame >= frame);
    if resident_bytes <= budget.hard_bytes {
        return Vec::new();
    }

    let need_total = resident_bytes.saturating_sub(budget.low_bytes);
    let frame_target = need_total.min(budget.evict_bytes_per_frame);
    let mut candidates = Vec::new();
    for resident in residents {
        let protected = resident.cell.level <= PINNED_COARSE_LEVEL
            || presented.contains(&resident.cell)
            || leases.is_protected(resident.cell, frame);
        if protected {
            leases.protected_eviction_attempts += 1;
        } else {
            candidates.push(resident);
        }
    }
    let victim_order = |a: &ResidentCell, b: &ResidentCell| {
        a.last_used_frame
            .cmp(&b.last_used_frame)
            .then_with(|| b.gpu_bytes.cmp(&a.gpu_bytes))
            .then_with(|| a.cell.cmp(&b.cell))
    };
    // Only a small batch can be evicted this frame. Partition in linear time
    // and sort that bounded prefix rather than sorting every resident cell
    // while pressure remains above the high watermark.
    if candidates.len() > DEFAULT_EVICT_CELLS_PER_FRAME {
        candidates.select_nth_unstable_by(DEFAULT_EVICT_CELLS_PER_FRAME, victim_order);
        candidates.truncate(DEFAULT_EVICT_CELLS_PER_FRAME);
    }
    candidates.sort_unstable_by(victim_order);

    let mut freed = 0usize;
    let mut victims = Vec::new();
    for candidate in candidates {
        if freed >= frame_target || victims.len() >= DEFAULT_EVICT_CELLS_PER_FRAME {
            break;
        }
        freed = freed.saturating_add(candidate.gpu_bytes);
        victims.push(candidate.cell);
    }
    victims
}

#[cfg(test)]
mod tests {
    use super::*;
    use vearth_core::cubesphere::Face;

    fn id(level: u8, i: u32) -> CellId {
        CellId {
            face: Face(0),
            level,
            i,
            j: 0,
        }
    }

    fn checked_plan(
        residents: impl IntoIterator<Item = ResidentCell>,
        resident_bytes: usize,
        frame: u64,
        leases: &mut LeaseBook,
        presented: &HashSet<CellId>,
        budget: ResidencyBudget,
    ) -> Vec<CellId> {
        let residents: HashMap<_, _> = residents.into_iter().map(|r| (r.cell, r)).collect();
        let mut reference = LeaseBook {
            leases: leases.leases.clone(),
            earliest_deadline: leases.earliest_deadline,
            protected_eviction_attempts: leases.protected_eviction_attempts,
            ..LeaseBook::default()
        };
        for &cell in residents.keys() {
            leases.register_resident(cell, frame);
        }
        for &cell in presented {
            leases.protect(cell, LeaseKind::Presented, frame);
        }
        let expected = reference_eviction_plan(
            residents.values().copied(),
            resident_bytes,
            frame,
            &mut reference,
            presented,
            budget,
        );
        let actual = eviction_plan(
            residents.len(),
            resident_bytes,
            frame,
            leases,
            budget,
            |cell| residents[&cell],
        );
        assert_eq!(actual, expected);
        assert_eq!(
            leases.protected_eviction_attempts(),
            reference.protected_eviction_attempts()
        );
        actual
    }

    #[test]
    fn under_hard_watermark_does_not_evict() {
        let mut leases = LeaseBook::default();
        let plan = checked_plan(
            [ResidentCell {
                cell: id(9, 0),
                gpu_bytes: 10,
                last_used_frame: 0,
            }],
            99,
            10,
            &mut leases,
            &HashSet::new(),
            ResidencyBudget {
                hard_bytes: 100,
                low_bytes: 80,
                evict_bytes_per_frame: 10,
            },
        );
        assert!(plan.is_empty());
    }

    #[test]
    fn eviction_is_incremental_lru_and_byte_bounded() {
        let residents = [
            ResidentCell {
                cell: id(9, 1),
                gpu_bytes: 6,
                last_used_frame: 1,
            },
            ResidentCell {
                cell: id(9, 2),
                gpu_bytes: 6,
                last_used_frame: 2,
            },
            ResidentCell {
                cell: id(9, 3),
                gpu_bytes: 6,
                last_used_frame: 3,
            },
        ];
        let mut leases = LeaseBook::default();
        let plan = checked_plan(
            residents,
            118,
            10,
            &mut leases,
            &HashSet::new(),
            ResidencyBudget {
                hard_bytes: 100,
                low_bytes: 80,
                evict_bytes_per_frame: 10,
            },
        );
        assert_eq!(plan, vec![id(9, 1), id(9, 2)]);
    }

    #[test]
    fn presented_leased_and_coarse_cells_are_never_victims() {
        let presented_cell = id(9, 1);
        let leased_cell = id(9, 2);
        let coarse_cell_l6 = id(6, 3);
        let coarse_cell_pinned = id(PINNED_COARSE_LEVEL, 3);
        let horizon_cell = id(10, 5);
        let ordinary_cell = id(9, 4);
        let residents = [
            presented_cell,
            leased_cell,
            coarse_cell_l6,
            coarse_cell_pinned,
            horizon_cell,
            ordinary_cell,
        ]
        .map(|cell| ResidentCell {
            cell,
            gpu_bytes: 10,
            last_used_frame: 0,
        });
        let mut leases = LeaseBook::default();
        leases.protect(leased_cell, LeaseKind::Destination, 20);
        leases.protect_horizon_ring(horizon_cell, 10);
        let presented = HashSet::from([presented_cell]);
        let plan = checked_plan(
            residents,
            160,
            10,
            &mut leases,
            &presented,
            ResidencyBudget {
                hard_bytes: 100,
                low_bytes: 80,
                evict_bytes_per_frame: 100,
            },
        );
        assert_eq!(plan, vec![ordinary_cell]);
        assert_eq!(leases.kind(leased_cell, 10), Some(LeaseKind::Destination));
        assert_eq!(
            leases.kind(horizon_cell, 10 + HORIZON_RING_LEASE_FRAMES),
            Some(LeaseKind::HorizonRing)
        );
        assert_eq!(
            leases.kind(horizon_cell, 10 + HORIZON_RING_LEASE_FRAMES + 1),
            None
        );
        assert_eq!(leases.protected_eviction_attempts(), 5);
    }

    #[test]
    fn expired_lease_becomes_evictable() {
        let cell = id(9, 1);
        let mut leases = LeaseBook::default();
        leases.protect(cell, LeaseKind::Guard, 5);
        let plan = checked_plan(
            [ResidentCell {
                cell,
                gpu_bytes: 20,
                last_used_frame: 0,
            }],
            120,
            6,
            &mut leases,
            &HashSet::new(),
            ResidencyBudget {
                hard_bytes: 100,
                low_bytes: 80,
                evict_bytes_per_frame: 20,
            },
        );
        assert_eq!(plan, vec![cell]);
        assert_eq!(leases.len(), 0);
    }

    #[test]
    fn expiry_deadline_preserves_inclusive_frames_and_renewals() {
        let [a, b, c] = [id(9, 1), id(9, 2), id(9, 3)];
        let mut leases = LeaseBook::default();
        leases.expire(u64::MAX);
        assert_eq!(leases.expiry_scans, 0);
        for cell in [a, b, c] {
            leases.register_resident(cell, 0);
        }
        leases.protect(a, LeaseKind::Presented, 10);
        leases.protect(b, LeaseKind::Guard, 20);
        leases.expire(10);
        assert_eq!(leases.expiry_scans, 0);
        assert!(leases.is_protected(a, 10));

        leases.protect(a, LeaseKind::Transition, 30);
        leases.protect(a, LeaseKind::Predicted, 29);
        assert_eq!(leases.kind(a, 30), Some(LeaseKind::Transition));
        // The old deadline is conservative after renewal. Its scan discovers
        // the next real deadline without expiring either surviving lease.
        leases.expire(11);
        assert_eq!(leases.expiry_scans, 1);
        assert_eq!(leases.earliest_deadline, Some(20));
        leases.protect(c, LeaseKind::Destination, 15);
        leases.expire(15);
        assert_eq!(leases.expiry_scans, 1);
        assert!(leases.evictable.is_empty());
        leases.expire(16);
        assert_eq!(leases.expiry_scans, 2);
        assert_eq!(leases.evictable, HashSet::from([CellKey::from(c)]));
        assert_eq!(leases.earliest_deadline, Some(20));
        leases.expire(20);
        assert_eq!(leases.expiry_scans, 2);
        leases.expire(21);
        assert_eq!(leases.expiry_scans, 3);
        assert_eq!(leases.earliest_deadline, Some(30));
        leases.expire(30);
        assert_eq!(leases.expiry_scans, 3);
        leases.expire(31);
        assert_eq!(leases.expiry_scans, 4);
        assert!(leases.is_empty());
        assert_eq!(leases.earliest_deadline, None);
        assert_eq!(leases.evictable.len(), 3);

        leases.protect(a, LeaseKind::Presented, u64::MAX);
        leases.expire(u64::MAX);
        assert_eq!(leases.expiry_scans, 4);
        assert!(leases.is_protected(a, u64::MAX));
        assert!(!leases.evictable.contains(&CellKey::from(a)));
    }

    #[test]
    fn eligibility_tracks_registration_renewal_expiry_and_removal() {
        let cell = id(9, 3);
        let key = CellKey::from(cell);
        let mut leases = LeaseBook::default();
        leases.protect(cell, LeaseKind::Destination, 8);
        leases.register_resident(cell, 4);
        leases.register_resident(cell, 4);
        assert_eq!(leases.registered.len(), 1);
        assert!(leases.evictable.is_empty());
        leases.protect(cell, LeaseKind::Presented, 6);
        assert_eq!(leases.kind(cell, 8), Some(LeaseKind::Destination));
        leases.protect(cell, LeaseKind::Guard, 8);
        assert_eq!(leases.kind(cell, 8), Some(LeaseKind::Guard));
        leases.expire(8);
        assert!(leases.evictable.is_empty());
        leases.expire(9);
        assert!(leases.evictable.contains(&key));
        leases.protect(cell, LeaseKind::Transition, 13);
        assert!(leases.evictable.is_empty());
        leases.unregister_resident(cell);
        leases.expire(14);
        assert!(leases.evictable.is_empty());
        assert!(leases.registered.is_empty());

        // Registration may precede this frame's expiry scan.
        leases.protect(cell, LeaseKind::Predicted, 15);
        leases.register_resident(cell, 16);
        assert!(leases.evictable.contains(&key));
        leases.unregister_resident(cell);
        leases.protect(cell, LeaseKind::Destination, 30);
        leases.register_resident(cell, 17);
        assert!(leases.evictable.is_empty());
        leases.unregister_resident(cell);
        leases.register_resident(cell, 31);
        leases.expire(31);
        assert!(leases.evictable.contains(&key));
        leases.register_resident(id(PINNED_COARSE_LEVEL, 3), 31);
        leases.protect(id(PINNED_COARSE_LEVEL, 3), LeaseKind::Presented, 31);
        leases.expire(32);
        assert_eq!(leases.registered, HashSet::from([key]));
        assert_eq!(leases.evictable, HashSet::from([key]));
    }

    #[test]
    fn protected_residency_needs_no_candidate_metadata_lookups() {
        let mut leases = LeaseBook::default();
        for i in 0..128 {
            let cell = id(9, i);
            leases.register_resident(cell, 7);
            leases.protect(cell, LeaseKind::Presented, 11);
        }
        leases.register_resident(id(PINNED_COARSE_LEVEL, 0), 7);
        let victims = eviction_plan(
            129,
            usize::MAX,
            7,
            &mut leases,
            ResidencyBudget::default(),
            |_| panic!("protected residents must not be scanned"),
        );
        assert!(victims.is_empty());
        assert_eq!(leases.protected_eviction_attempts(), 129);
        leases.expire(12);
        // Even eligible records need no lookup below the high watermark.
        assert!(
            eviction_plan(
                129,
                0,
                12,
                &mut leases,
                ResidencyBudget::default(),
                |_| panic!("below-watermark residents must not be scanned"),
            )
            .is_empty()
        );
        assert_eq!(leases.protected_eviction_attempts(), 129);
    }

    #[test]
    fn eligibility_preserves_zero_byte_order_and_oversize_progress() {
        let zeroes = (0..130).map(|i| ResidentCell {
            cell: id(9, i),
            gpu_bytes: 0,
            last_used_frame: 0,
        });
        let plan = checked_plan(
            zeroes,
            1000,
            1,
            &mut LeaseBook::default(),
            &HashSet::new(),
            ResidencyBudget {
                hard_bytes: 100,
                low_bytes: 80,
                evict_bytes_per_frame: 10,
            },
        );
        assert_eq!(plan, (0..64).map(|i| id(9, i)).collect::<Vec<_>>());
        let residents = [8, 9, 7].map(|i| ResidentCell {
            cell: id(9, i),
            gpu_bytes: if i == 7 { 1000 } else { 2000 },
            last_used_frame: 0,
        });
        assert_eq!(
            checked_plan(
                residents,
                5000,
                1,
                &mut LeaseBook::default(),
                &HashSet::new(),
                ResidencyBudget {
                    hard_bytes: 100,
                    low_bytes: 80,
                    evict_bytes_per_frame: 10,
                },
            ),
            [id(9, 8)]
        );
    }

    #[test]
    fn eligibility_matches_full_scan_through_deterministic_resident_events() {
        let mut indexed = LeaseBook::default();
        let mut reference = LeaseBook::default();
        let mut residents = HashMap::<CellId, ResidentCell>::new();
        let mut rng = 0x4a95_b20d_6327_80c1_u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let kinds = [
            LeaseKind::Presented,
            LeaseKind::Transition,
            LeaseKind::RequiredAncestor,
            LeaseKind::Guard,
            LeaseKind::HorizonRing,
            LeaseKind::Predicted,
            LeaseKind::Destination,
        ];
        for frame in 0..640_u64 {
            if frame == 193 || frame == 401 {
                residents.clear();
                indexed = LeaseBook::default();
                reference = LeaseBook::default();
            }
            for _ in 0..12 {
                let random = next();
                let level = 7 + ((random >> 9) % 5) as u8;
                let cell = id(level, ((random >> 20) % 64) as u32);
                match random % 7 {
                    0 | 1 => {
                        let record = ResidentCell {
                            cell,
                            gpu_bytes: [0, 5, 20, 100, 1000][(random >> 32) as usize % 5],
                            last_used_frame: frame.saturating_sub((random >> 40) % 8),
                        };
                        residents.insert(cell, record);
                        indexed.register_resident(cell, frame);
                    }
                    2 | 3 => {
                        let kind = kinds[(random >> 35) as usize % kinds.len()];
                        let until = frame.saturating_sub(3).saturating_add((random >> 42) % 15);
                        indexed.protect(cell, kind, until);
                        reference.protect(cell, kind, until);
                    }
                    4 => {
                        residents.remove(&cell);
                        indexed.unregister_resident(cell);
                    }
                    5 => {
                        if let Some(record) = residents.get_mut(&cell) {
                            record.last_used_frame = frame;
                        }
                    }
                    _ => {
                        indexed.expire(frame);
                        reference.expire(frame);
                    }
                }
            }
            let presented: HashSet<_> = residents
                .keys()
                .copied()
                .filter(|cell| (u64::from(cell.i) + frame) % 11 < 3)
                .collect();
            for &cell in &presented {
                let kind = if (cell.i + frame as u32).is_multiple_of(2) {
                    LeaseKind::Presented
                } else {
                    LeaseKind::Transition
                };
                indexed.protect(cell, kind, frame + 4);
                reference.protect(cell, kind, frame + 4);
                residents.get_mut(&cell).unwrap().last_used_frame = frame;
            }
            let total = residents.values().map(|r| r.gpu_bytes).sum::<usize>();
            let budget = if frame.is_multiple_of(9) {
                ResidencyBudget {
                    hard_bytes: total,
                    low_bytes: total.saturating_sub(10),
                    evict_bytes_per_frame: 13,
                }
            } else {
                ResidencyBudget {
                    hard_bytes: 600,
                    low_bytes: [0, 540, 900][frame as usize % 3],
                    evict_bytes_per_frame: [0, 15, 500, usize::MAX][frame as usize % 4],
                }
            };
            let expected = reference_eviction_plan(
                residents.values().copied(),
                total,
                frame,
                &mut reference,
                &presented,
                budget,
            );
            let mut lookups = 0;
            let actual = eviction_plan(
                residents.len(),
                total,
                frame,
                &mut indexed,
                budget,
                |cell| {
                    lookups += 1;
                    residents[&cell]
                },
            );
            let expected_eligible: HashSet<_> = residents
                .keys()
                .copied()
                .filter(|cell| {
                    cell.level > PINNED_COARSE_LEVEL && !reference.is_protected(*cell, frame)
                })
                .map(CellKey::from)
                .collect();
            assert_eq!(indexed.evictable, expected_eligible, "frame {frame}");
            assert_eq!(actual, expected, "victims at frame {frame}");
            assert_eq!(
                indexed.protected_eviction_attempts(),
                reference.protected_eviction_attempts(),
                "protected count at frame {frame}"
            );
            assert_eq!(
                lookups,
                if total > budget.validated().hard_bytes {
                    expected_eligible.len()
                } else {
                    0
                }
            );
            let expected_freed: usize = expected.iter().map(|cell| residents[cell].gpu_bytes).sum();
            let mut freed = 0;
            for cell in actual {
                freed += residents.remove(&cell).unwrap().gpu_bytes;
                indexed.unregister_resident(cell);
            }
            assert_eq!(freed, expected_freed, "freed bytes at frame {frame}");
            assert_eq!(
                indexed.registered,
                residents
                    .keys()
                    .copied()
                    .filter(|cell| cell.level > PINNED_COARSE_LEVEL)
                    .map(CellKey::from)
                    .collect()
            );
        }
    }

    #[test]
    fn pressure_adaptive_eviction_budget_scales_smoothly_to_48_mib() {
        let budget = ResidencyBudget::default();
        let low = budget.low_bytes as u64;
        let hard = budget.hard_bytes as u64;

        assert_eq!(
            budget.effective_evict_budget(0),
            (
                DEFAULT_EVICT_CELLS_PER_FRAME,
                DEFAULT_EVICT_BYTES_PER_FRAME as u64
            )
        );
        assert_eq!(
            budget.effective_evict_budget(low),
            (
                DEFAULT_EVICT_CELLS_PER_FRAME,
                DEFAULT_EVICT_BYTES_PER_FRAME as u64
            )
        );

        let mid = low + (hard - low) / 2;
        let (mid_cells, mid_bytes) = budget.effective_evict_budget(mid);
        assert_eq!(mid_cells, 160);
        assert_eq!(mid_bytes, 28 * 1024 * 1024);

        assert_eq!(
            budget.effective_evict_budget(hard),
            (
                MAX_PRESSURE_EVICT_CELLS_PER_FRAME,
                MAX_PRESSURE_EVICT_BYTES_PER_FRAME as u64
            )
        );
        assert_eq!(
            budget.effective_evict_budget(hard + 512 * 1024 * 1024),
            (
                MAX_PRESSURE_EVICT_CELLS_PER_FRAME,
                MAX_PRESSURE_EVICT_BYTES_PER_FRAME as u64
            )
        );
    }

    #[test]
    fn upload_backpressure_throttles_speculative_uploads_at_hard_cap() {
        let budget = ResidencyBudget::default();
        let hard = budget.hard_bytes as u64;

        assert!(budget.allows_upload(hard - 1, false));
        assert!(budget.allows_upload(hard - 1, true));
        assert!(!budget.allows_upload(hard, false));
        assert!(budget.allows_upload(hard, true));
        assert!(!budget.allows_upload(hard + 256 * 1024 * 1024, false));
        assert!(budget.allows_upload(hard + 256 * 1024 * 1024, true));
    }

    #[test]
    fn eviction_plan_scales_to_pressure_budget_above_hard_cap() {
        let budget = ResidencyBudget::default();
        let mut leases = LeaseBook::default();
        let mut residents = HashMap::new();
        // 300 unleased cells of 512 KiB each (150 MiB total evictable).
        for i in 0..300u32 {
            let cell = id(15, i);
            leases.register_resident(cell, 100);
            residents.insert(
                cell,
                ResidentCell {
                    cell,
                    gpu_bytes: 512 * 1024,
                    last_used_frame: u64::from(i),
                },
            );
        }
        // Overshoot hard cap by 64 MiB (1088 MiB resident, 168 MiB above low_bytes).
        let resident_bytes = budget.hard_bytes + 64 * 1024 * 1024;
        let victims = eviction_plan(
            residents.len(),
            resident_bytes,
            100,
            &mut leases,
            budget,
            |cell| residents[&cell],
        );
        // At 512 KiB/cell, 48 MiB target takes exactly 96 cells (well above legacy 8 MiB / 16 cells).
        assert_eq!(victims.len(), 96);
        let freed: usize = victims.iter().map(|c| residents[c].gpu_bytes).sum();
        assert_eq!(freed, MAX_PRESSURE_EVICT_BYTES_PER_FRAME);

        // Also verify the 256-cell cap when cells are smaller (128 KiB each).
        let mut small_leases = LeaseBook::default();
        let mut small_residents = HashMap::new();
        for i in 0..320u32 {
            let cell = id(15, i);
            small_leases.register_resident(cell, 100);
            small_residents.insert(
                cell,
                ResidentCell {
                    cell,
                    gpu_bytes: 128 * 1024,
                    last_used_frame: u64::from(i),
                },
            );
        }
        let small_victims = eviction_plan(
            small_residents.len(),
            resident_bytes,
            100,
            &mut small_leases,
            budget,
            |cell| small_residents[&cell],
        );
        assert_eq!(small_victims.len(), MAX_PRESSURE_EVICT_CELLS_PER_FRAME);
    }
}
