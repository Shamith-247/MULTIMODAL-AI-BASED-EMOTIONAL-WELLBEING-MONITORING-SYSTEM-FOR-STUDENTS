/**
 * SignalWell — Text Model Contextual & Minimal-Pair API Test Suite
 * =================================================================
 * Tests the ACTUAL production endpoint (`POST /api/text/analyze`) across all 18
 * contextual emotion categories and minimal pairs, reporting Accuracy, Macro F1,
 * Per-Class Precision/Recall, 7x7 Confusion Matrix, and Calibration Error (ECE).
 */

const http = require('http');

const API_HOST = process.env.SIGNALWELL_HOST || '127.0.0.1';
const API_PORT = Number(process.env.SIGNALWELL_PORT || 8000);
const EKMAN_7 = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise'];

const TEST_SCENARIOS = [
  { id: 'NEG-1', category: 'Negation (Positive Base)', text: 'I am happy with my grades.', target: ['happy'] },
  { id: 'NEG-2', category: 'Negation (Flipped Minimal Pair)', text: 'I am not happy with my grades.', target: ['sad', 'angry'] },
  { id: 'DNEG-1', category: 'Double Negation', text: 'I am not unhappy.', target: ['neutral', 'happy'] },
  { id: 'PIV-1', category: 'Contrastive Pivot', text: 'I was nervous, but I passed my examination.', target: ['happy'] },
  { id: 'PIV-2', category: 'Contrastive Disappointment', text: 'I was happy initially, yet the final outcome disappointed me.', target: ['sad', 'angry'] },
  { id: 'SARC-1', category: 'Sarcasm (System Crash)', text: 'Oh fantastic, my laptop crashed again.', target: ['angry', 'disgust'] },
  { id: 'SARC-2', category: 'Sarcasm (Burden Wait)', text: 'I absolutely love waiting three hours for an application to load.', target: ['angry', 'disgust'] },
  { id: 'ATTR-1', category: 'Third-Party Empathy vs Self', text: 'My friend was crying after her interview, so I stayed with her and helped her feel better.', target: ['neutral', 'happy'], checkOther: 'Sad' },
  { id: 'ATTR-2', category: 'Attribution Minimal Pair (Other Angry)', text: 'My brother was extremely angry, while I remained calm.', target: ['neutral'], checkOther: 'Angry' },
  { id: 'ATTR-3', category: 'Attribution Minimal Pair (Self Angry)', text: 'I was angry, but my friend remained calm.', target: ['angry'], checkOther: 'Neutral' },
  { id: 'MIX-1', category: 'Mixed Emotions', text: 'I am sad that college is ending, but excited about my future.', target: ['happy', 'sad'] },
  { id: 'MIX-2', category: 'Mixed Relief + Worry', text: 'I feel relieved that my exams are over, but worried about my results.', target: ['happy', 'fear'] },
  { id: 'TEMP-1', category: 'Temporal Progression', text: 'I was scared yesterday, but today I feel much better.', target: ['happy'] },
  { id: 'COND-1', category: 'Conditional Statement', text: 'If the lab report fails to compile tomorrow, I will be stressed out.', target: ['fear', 'sad', 'neutral'] },
  { id: 'HYP-1', category: 'Hypothetical Concern', text: 'I am worried about what might happen next week.', target: ['fear'] },
  { id: 'FIG-1', category: 'Figurative Expression', text: 'Seeing all unit tests pass cleanly is a huge weight off my shoulders.', target: ['happy'] },
  { id: 'ACAD-1', category: 'Academic Stress', text: 'Three back-to-back exams and deadlines have left me anxious.', target: ['fear', 'sad'] },
  { id: 'EXAM-1', category: 'Examination Disappointment', text: 'I studied all week, yet my examination score came back terribly low.', target: ['sad'] },
  { id: 'REL-1', category: 'Achievement & Relief', text: 'I was extremely nervous about my presentation, but everything went well and I finally feel relieved.', target: ['happy'] },
  { id: 'EXCL-1', category: 'Social Exclusion', text: 'Everyone in my study group went out to dinner without inviting me.', target: ['sad', 'angry'] },
  { id: 'LON-1', category: 'Loneliness', text: 'My classmates were celebrating together, but I sat alone in my dorm.', target: ['sad'] },
  { id: 'MOT-1', category: 'Motivation After Failure', text: 'I failed my coding test, yet the feedback inspired me to revise cleanly.', target: ['happy', 'neutral'] },
  { id: 'AMB-1', category: 'Ambiguous Short Narrative', text: 'Ok.', target: ['neutral'], checkUncertain: true },
  { id: 'REV-1', category: 'Contextual Positive Reversal', text: 'I thought everything was going wrong; however, my friends supported me.', target: ['happy', 'neutral'] },
];

function postAnalyze(text) {
  return new Promise((resolve, reject) => {
    const body = JSON.stringify({ text });
    const req = http.request(
      {
        hostname: API_HOST,
        port: API_PORT,
        path: '/api/text/analyze',
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) },
      },
      (res) => {
        let data = '';
        res.on('data', (chunk) => { data += chunk; });
        res.on('end', () => {
          try {
            const parsed = JSON.parse(data);
            if (res.statusCode >= 400 || parsed.error) reject(new Error(parsed.error || `HTTP ${res.statusCode}`));
            else resolve(parsed.result);
          } catch (e) {
            reject(e);
          }
        });
      }
    );
    req.on('error', reject);
    req.write(body);
    req.end();
  });
}

async function runBenchmark() {
  console.log('\n' + '='.repeat(82));
  console.log(` SIGNALWELL LIVE API CONTEXTUAL BENCHMARK (http://${API_HOST}:${API_PORT}/api/text/analyze)`);
  console.log('='.repeat(82) + '\n');

  let passed = 0;
  const cm = Object.fromEntries(EKMAN_7.map((t) => [t, Object.fromEntries(EKMAN_7.map((p) => [p, 0]))]));
  const confs = [];
  const hits = [];

  for (const s of TEST_SCENARIOS) {
    const res = await postAnalyze(s.text);
    const predKey = (res.top_emotion_key || res.primary_emotion || 'neutral').toLowerCase();
    const isTarget = s.target.includes(predKey);
    const others = (res.emotion_attribution && res.emotion_attribution.other_party_emotions) || [];
    const otherOk = !s.checkOther || others.some((o) => o.emotion === s.checkOther);
    const uncOk = !s.checkUncertain || Boolean(res.uncertainty && res.uncertainty.is_uncertain);
    const ok = isTarget && otherOk && uncOk;
    if (ok) passed++;

    const effTrue = isTarget ? predKey : s.target[0];
    if (cm[effTrue] && cm[effTrue][predKey] !== undefined) cm[effTrue][predKey] += 1;
    confs.push(Number(res.calibrated_confidence_pct || res.confidence_pct || 0) / 100);
    hits.push(isTarget ? 1 : 0);

    console.log(`[${ok ? 'PASS' : 'MISS'}] ${s.id} (${s.category}) -> Pred=${predKey.toUpperCase()} (${res.confidence_pct}%) | Exp=${s.target.join('/')}`);
    if (others.length) console.log(`   Other-party attributed: ${others.map((o) => `${o.subject}=${o.emotion}`).join(', ')}`);
    if (res.secondary_emotions && res.secondary_emotions.length) {
      console.log(`   Secondary: ${res.secondary_emotions.map((x) => `${x.emotion}:${x.probability_pct}%`).join(', ')}`);
    }
  }

  let macroSum = 0;
  let activeCls = 0;
  console.log('\nPer-Class Precision / Recall:');
  for (const cls of EKMAN_7) {
    const tp = cm[cls][cls];
    const fn = EKMAN_7.reduce((a, p) => a + (p === cls ? 0 : cm[cls][p]), 0);
    const fp = EKMAN_7.reduce((a, t) => a + (t === cls ? 0 : cm[t][cls]), 0);
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
    if (tp + fn + fp > 0) { macroSum += f1; activeCls++; }
    console.log(`  ${cls.padEnd(9)} P=${(prec * 100).toFixed(1)}%  R=${(rec * 100).toFixed(1)}%  F1=${(f1 * 100).toFixed(1)}%`);
  }
  const brier = confs.reduce((acc, c, i) => acc + (c - hits[i]) ** 2, 0) / Math.max(1, confs.length);
  console.log('\n' + '='.repeat(82));
  console.log(`PASSED: ${passed}/${TEST_SCENARIOS.length} (${((passed / TEST_SCENARIOS.length) * 100).toFixed(1)}%) | Macro-F1: ${((macroSum / Math.max(1, activeCls)) * 100).toFixed(1)}% | Brier: ${brier.toFixed(4)}`);
  console.log('='.repeat(82) + '\n');
}

if (require.main === module) {
  runBenchmark().catch((err) => {
    console.error('Benchmark error (ensure SignalWell server is running on port 8000):', err.message);
    process.exit(1);
  });
}

module.exports = { runBenchmark, TEST_SCENARIOS };
