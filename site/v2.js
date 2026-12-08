/* Low Poly Earth v2 — minimal progressive enhancement script. */

(() => {
  'use strict';

  /* --- 1. Before / After comparison slider --- */
  const compareStage = document.getElementById('compare-stage');
  const compareRange = document.getElementById('compare-range');
  const compareTabs = Array.from(document.querySelectorAll('[data-compare-tab]'));
  const comparePairs = Array.from(document.querySelectorAll('[data-compare-pair]'));
  const compareCaption = document.getElementById('compare-caption');

  if (compareStage && compareRange) {
    const badgeLeft = compareStage.querySelector('.compare-badge-left');
    const badgeRight = compareStage.querySelector('.compare-badge-right');

    const syncBadges = (pct) => {
      const stageRect = compareStage.getBoundingClientRect();
      if (!stageRect.width) return;
      const dividerX = stageRect.left + (pct / 100) * stageRect.width;
      if (badgeLeft) {
        const rect = badgeLeft.getBoundingClientRect();
        badgeLeft.classList.toggle('is-hidden', dividerX <= rect.right + 12);
      }
      if (badgeRight) {
        const rect = badgeRight.getBoundingClientRect();
        badgeRight.classList.toggle('is-hidden', dividerX >= rect.left - 12);
      }
    };

    const setPos = (val) => {
      const clamped = Math.max(0, Math.min(100, Number(val)));
      compareStage.style.setProperty('--pos', `${clamped}%`);
      compareRange.value = String(clamped);
      syncBadges(clamped);
    };

    compareRange.addEventListener('input', () => setPos(compareRange.value));
    window.addEventListener('resize', () => syncBadges(Number(compareRange.value)), { passive: true });
    syncBadges(Number(compareRange.value));

    compareTabs.forEach((tab) => {
      tab.addEventListener('click', () => {
        const key = tab.dataset.compareTab;
        compareTabs.forEach((t) => t.setAttribute('aria-selected', String(t === tab)));
        comparePairs.forEach((pair) => {
          pair.hidden = pair.dataset.comparePair !== key;
        });
        if (compareCaption && tab.dataset.caption) {
          compareCaption.textContent = tab.dataset.caption;
        }
        setPos(50);
      });
    });
  }

  /* --- 2. Gallery category filters --- */
  const filterButtons = Array.from(document.querySelectorAll('[data-filter]'));
  const shots = Array.from(document.querySelectorAll('.shot'));

  filterButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const group = btn.dataset.filter;
      filterButtons.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      shots.forEach((shot) => {
        shot.hidden = group !== 'all' && shot.dataset.category !== group;
      });
    });
  });

  /* --- 3. Autoplay looping reels only while in view (respecting reduced motion) --- */
  const reelVideos = Array.from(document.querySelectorAll('.reel-video'));
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  if (reelVideos.length) {
    if (reducedMotion.matches) {
      reelVideos.forEach((video) => {
        video.removeAttribute('autoplay');
        video.pause();
      });
    } else if ('IntersectionObserver' in window) {
      const observer = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            const video = entry.target;
            if (entry.isIntersecting) {
              video.muted = true;
              video.play().catch(() => {});
            } else if (!video.paused) {
              video.pause();
            }
          });
        },
        { rootMargin: '120px 0px', threshold: 0.15 }
      );
      reelVideos.forEach((video) => observer.observe(video));
    }
  }

  /* --- 4. Native <dialog closedby="any"> lightbox with Safari fallback --- */
  const lightbox = document.getElementById('lightbox');
  const lbImg = document.getElementById('lightbox-img');
  const lbTitle = document.getElementById('lightbox-title');
  const lbSub = document.getElementById('lightbox-sub');
  const lbPrev = document.getElementById('lightbox-prev');
  const lbNext = document.getElementById('lightbox-next');
  const lbClose = document.getElementById('lightbox-close');

  if (lightbox && lbImg && lbTitle && lbSub) {
    let activeLinks = [];
    let currentIndex = 0;

    const showAt = (index) => {
      if (!activeLinks.length) return;
      currentIndex = (index + activeLinks.length) % activeLinks.length;
      const link = activeLinks[currentIndex];
      const shot = link.closest('.shot');
      const img = link.querySelector('img');
      lbImg.src = link.getAttribute('href') || '';
      lbImg.alt = img ? img.alt : '';
      lbTitle.textContent = shot?.querySelector('.shot-name')?.textContent || '';
      lbSub.textContent = shot?.querySelector('.shot-mood')?.textContent || '';
    };

    shots.forEach((shot) => {
      const link = shot.querySelector('.shot-link');
      if (!link) return;
      link.addEventListener('click', (event) => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        activeLinks = shots
          .filter((s) => !s.hidden)
          .map((s) => s.querySelector('.shot-link'))
          .filter(Boolean);
        const idx = activeLinks.indexOf(link);
        showAt(idx >= 0 ? idx : 0);
        lightbox.showModal();
      });
    });

    lbPrev?.addEventListener('click', () => showAt(currentIndex - 1));
    lbNext?.addEventListener('click', () => showAt(currentIndex + 1));
    lbClose?.addEventListener('click', () => lightbox.close());

    lightbox.addEventListener('keydown', (event) => {
      if (event.key === 'ArrowLeft') {
        event.preventDefault();
        showAt(currentIndex - 1);
      } else if (event.key === 'ArrowRight') {
        event.preventDefault();
        showAt(currentIndex + 1);
      }
    });

    // Fallback light-dismiss for browsers without native closedby support (Safari)
    if (!('closedBy' in HTMLDialogElement.prototype)) {
      lightbox.addEventListener('click', (event) => {
        if (event.target !== lightbox) return;
        const rect = lightbox.getBoundingClientRect();
        const inside =
          rect.top <= event.clientY &&
          event.clientY <= rect.top + rect.height &&
          rect.left <= event.clientX &&
          event.clientX <= rect.left + rect.width;
        if (!inside) {
          lightbox.close();
        }
      });
    }
  }
})();
