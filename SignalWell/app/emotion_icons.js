/**
 * SignalWell — Shared Custom SVG Emotion Illustration System
 * Replaces system-dependent Unicode emojis consistently across Dashboard,
 * Face Emotion Recognition, Text Emotion Recognition, Timeline, Reports & Modals.
 */
(function (global) {
  'use strict';

  const EKMAN_CLASSES = ['Happy', 'Sad', 'Disgust', 'Surprise', 'Fear', 'Angry', 'Neutral'];

  const EMOTION_COLORS = {
    Happy: '#34D399',     // Gentle aurora emerald
    Sad: '#60A5FA',       // Calm midnight blue
    Disgust: '#A3E635',   // Crisp botanical lime
    Surprise: '#F472B6',  // Soft aurora magenta-rose
    Fear: '#FBBF24',      // Warm amber
    Angry: '#F87171',     // Controlled coral-crimson
    Neutral: '#C4B5FD',   // Soft lavender-slate
    Uncertain: '#22D3EE'  // Aurora cyan status ring
  };

  const EMOTION_AU = {
    Happy: 'Natural smile & raised cheeks (AU12)',
    Sad: 'Raised inner brows & lowered mouth (AU1+AU4)',
    Disgust: 'Wrinkled nose bridge & raised upper lip (AU9)',
    Surprise: 'Arched brows, wide eyes & open mouth (AU1+AU2+AU5)',
    Fear: 'Tense brows, widened eyes & tense mouth (AU20)',
    Angry: 'Furrowed brows & tense mouth (AU4)',
    Neutral: 'Relaxed brows, eyes & mouth (AU0)',
    Uncertain: 'Low margin / transitional frame'
  };

  function normalizeEmotionKey(name) {
    if (!name) return 'Neutral';
    const clean = String(name).trim().toLowerCase();
    const map = {
      happy: 'Happy',
      happiness: 'Happy',
      sad: 'Sad',
      sadness: 'Sad',
      disgust: 'Disgust',
      disgusted: 'Disgust',
      surprise: 'Surprise',
      surprised: 'Surprise',
      fear: 'Fear',
      fearful: 'Fear',
      angry: 'Angry',
      anger: 'Angry',
      neutral: 'Neutral',
      uncertain: 'Uncertain'
    };
    return map[clean] || 'Neutral';
  }

  function getEmotionSvg(name, size = 24, customColor = null) {
    const key = normalizeEmotionKey(name);
    const col = customColor || EMOTION_COLORS[key] || EMOTION_COLORS.Neutral;

    if (key === 'Uncertain') {
      // Dedicated calibration / split-signal status icon (not an 8th facial expression)
      return `<svg class="sw-emo-svg" width="${size}" height="${size}" viewBox="0 0 48 48" fill="none" stroke="${col}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <circle cx="24" cy="24" r="18" fill="${col}" fill-opacity="0.10" stroke-dasharray="6 4"/>
        <circle cx="24" cy="24" r="11" stroke-opacity="0.45"/>
        <path d="M19.5 19.5a4.8 4.8 0 0 1 9 1.6c0 2.6-4.5 3.3-4.5 5.9"/>
        <circle cx="24" cy="33.2" r="1.7" fill="${col}" stroke="none"/>
      </svg>`;
    }

    const anatomy = {
      // Happy: natural smiling crescent mouth & soft raised cheek arcs
      Happy: `
        <path d="M14.5 18.2c1.6-1.4 3.8-1.4 5.4 0" stroke-opacity="0.72"/>
        <path d="M28.1 18.2c1.6-1.4 3.8-1.4 5.4 0" stroke-opacity="0.72"/>
        <path d="M14.8 22.2c1.5-2 3.6-2 5 0"/>
        <path d="M28.2 22.2c1.5-2 3.6-2 5 0"/>
        <path d="M12.4 26.8c1.6-.8 3-.3 3.8.6" stroke-opacity="0.62"/>
        <path d="M35.6 26.8c-1.6-.8-3-.3-3.8.6" stroke-opacity="0.62"/>
        <path d="M15.8 29.2c2.4 5 14 5 16.4 0"/>`,
      // Sad: raised inner eyebrows & downward mouth corners
      Sad: `
        <path d="M13.6 18.4l6-2.8"/>
        <path d="M34.4 18.4l-6-2.8"/>
        <circle cx="17.8" cy="22.8" r="1.8" fill="${col}" stroke="none"/>
        <circle cx="30.2" cy="22.8" r="1.8" fill="${col}" stroke="none"/>
        <path d="M16.4 34.4c2.4-3.8 12.8-3.8 15.2 0"/>`,
      // Disgust: furrowed nose bridge & raised asymmetrical upper lip
      Disgust: `
        <path d="M13.8 17.6l5.6 2"/>
        <path d="M34.2 17.6l-5.6 2"/>
        <path d="M15.2 22.6h4.2M28.6 22.6h4.2"/>
        <path d="M20.6 25.8c1.6-1.8 5.2-1.8 6.8 0"/>
        <path d="M16.4 32.8c2.2-2.8 5.2.2 7.6-1.6 2.4 1.8 5.4-1.2 7.6 1.6"/>`,
      // Surprise: high arched eyebrows, widened eyes & oval open mouth
      Surprise: `
        <path d="M14 14.8c2-2 4.8-2 6.8 0"/>
        <path d="M27.2 14.8c2-2 4.8-2 6.8 0"/>
        <circle cx="17.5" cy="21.8" r="2.7"/>
        <circle cx="30.5" cy="21.8" r="2.7"/>
        <ellipse cx="24" cy="32.2" rx="3.8" ry="5.1"/>`,
      // Fear: tense raised-center brows, widened eyes & tense rectangular mouth
      Fear: `
        <path d="M13.6 17.2l5.8-1.6"/>
        <path d="M34.4 17.2l-5.8-1.6"/>
        <circle cx="17.6" cy="22.2" r="2.5"/>
        <circle cx="30.4" cy="22.2" r="2.5"/>
        <rect x="16.8" y="29.8" width="14.4" height="4.8" rx="2.4"/>`,
      // Angry: sharply furrowed inner brows & tense downturned mouth
      Angry: `
        <path d="M13.8 16l6.8 3.6"/>
        <path d="M34.2 16l-6.8 3.6"/>
        <circle cx="18" cy="22.8" r="1.8" fill="${col}" stroke="none"/>
        <circle cx="30" cy="22.8" r="1.8" fill="${col}" stroke="none"/>
        <path d="M16.8 33.2c2.5-2.5 11.9-2.5 14.4 0"/>`,
      // Neutral: relaxed brows, balanced eyes & calm straight mouth
      Neutral: `
        <path d="M14.5 17.6h6M27.5 17.6h6" stroke-opacity="0.82"/>
        <circle cx="17.8" cy="22.4" r="1.7" fill="${col}" stroke="none"/>
        <circle cx="30.2" cy="22.4" r="1.7" fill="${col}" stroke="none"/>
        <line x1="17.5" y1="31.2" x2="30.5" y2="31.2"/>`
    };

    return `<svg class="sw-emo-svg" width="${size}" height="${size}" viewBox="0 0 48 48" fill="none" stroke="${col}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <circle cx="24" cy="24" r="18" fill="${col}" fill-opacity="0.11"/>
      ${anatomy[key] || anatomy.Neutral}
    </svg>`;
  }

  function drawEmotionCanvasEmblem(ctx, name, isUnc, cx, cy, r, col) {
    const key = isUnc ? 'Uncertain' : normalizeEmotionKey(name);
    ctx.save();
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.lineWidth = 2;
    ctx.beginPath();
    if (key === 'Uncertain') ctx.setLineDash([3, 3]);
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
    if (key === 'Uncertain') {
      ctx.beginPath(); ctx.arc(cx, cy, r * 0.28, 0, Math.PI * 2); ctx.fill();
    } else if (key === 'Happy') {
      ctx.beginPath(); ctx.arc(cx, cy + 1, r * 0.50, 0.2, Math.PI - 0.2); ctx.stroke();
    } else if (key === 'Sad' || key === 'Angry') {
      ctx.beginPath(); ctx.arc(cx, cy + r * 0.55, r * 0.45, Math.PI + 0.25, -0.25); ctx.stroke();
    } else if (key === 'Surprise') {
      ctx.beginPath(); ctx.arc(cx, cy + 2, r * 0.34, 0, Math.PI * 2); ctx.stroke();
    } else {
      ctx.beginPath(); ctx.moveTo(cx - r * 0.44, cy + 2); ctx.lineTo(cx + r * 0.44, cy + 2); ctx.stroke();
    }
    ctx.restore();
  }

  global.SignalWellEmotions = {
    EKMAN_CLASSES,
    EMOTION_COLORS,
    EMOTION_AU,
    normalizeEmotionKey,
    getEmotionSvg,
    drawEmotionCanvasEmblem
  };
})(window);
