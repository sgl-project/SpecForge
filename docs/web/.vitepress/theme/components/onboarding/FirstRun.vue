<script setup lang="ts">
import { nextTick, onMounted, ref } from 'vue'
import { withBase } from 'vitepress'
import script from '../../../../scripts/specforge-first-run.sh?raw'

const steps = [
  { title: 'Check your server', short: 'Check', hint: 'No training', action: 'check', marker: 'CHECK PASSED' },
  { title: 'Train for 50 steps and export', short: 'Train', hint: 'Stops at step 50', action: 'train', marker: 'DRAFT SAVED' },
  { title: 'Compare speed', short: 'Compare', hint: 'Optional · 8 questions', action: 'compare', marker: 'COMPARISON COMPLETE' },
]
const setup = `(set -C
cat > specforge-first-run.sh <<'SPEC_FORGE_FILE' && bash specforge-first-run.sh check
${script.trimEnd()}
SPEC_FORGE_FILE
)`
const download = 'data:text/plain;charset=utf-8,' + encodeURIComponent(script)
const step = ref(0)
const gpus = ref(4)
const status = ref('')
const heading = ref<HTMLElement>()
const dialog = ref<HTMLDialogElement>()
const advanced = withBase('/advanced.html')

onMounted(() => {
  // Keep links shared before the cookbook moved to Advanced.
  if (new URLSearchParams(location.hash.slice(1)).has('preset')) {
    location.replace(advanced + location.hash)
  }
})

async function show(index: number) {
  step.value = index
  status.value = ''
  await nextTick()
  heading.value?.focus({ preventScroll: true })
  heading.value?.scrollIntoView({ block: 'nearest' })
}

async function copy(text: string) {
  try {
    await navigator.clipboard.writeText(text)
    status.value = 'Copied. Paste in Bash on the server.'
    dialog.value?.close()
  } catch {
    status.value = 'Select and copy the command manually.'
    if (text === setup && !dialog.value?.open) dialog.value?.showModal()
  }
}
</script>

<template>
  <div class="first-run">
    <header>
      <div>
        <div class="label">Qwen3-8B &nbsp; / &nbsp; DFlash &nbsp; / &nbsp; 50 steps</div>
        <h1>Train your first draft</h1>
        <p>A draft is a small model that suggests the next few tokens for Qwen to verify.
          Train one on sample conversations and save it to your server. Your Qwen weights stay unchanged.</p>
      </div>
      <figure>
        <div class="diagram" :aria-label="`GPU 0 runs Qwen. GPUs 1 to ${gpus - 1} train the draft.`" role="img">
          <div>Runs Qwen<span class="chip">0</span></div>
          <span aria-hidden="true">→</span>
          <div>Train the draft together
            <div class="chips"><span v-for="n in gpus - 1" :key="n" class="chip">{{ n }}</span></div>
          </div>
        </div>
        <figcaption>Preview the layout
          <button v-for="n in [4, 8]" :key="n" :aria-pressed="gpus === n" @click="gpus = n">{{ n }} GPUs</button>
        </figcaption>
      </figure>
    </header>
    <section class="fit">
      <p><strong>For this demo</strong> &nbsp; One Linux server with 4 or 8 free NVIDIA GPUs, a CUDA 13 compatible driver,
        GPU-enabled Docker and internet access. The script detects your GPU count.</p>
      <details>
        <summary>Different setup?</summary>
        <p>Use high-memory GPUs such as H200, B200 or GB300. The check reports free memory.
          Model loading and training can still run out of memory.</p>
        <p>Already using Slurm with Pyxis? Allocate one node and use the ARM64 image on GB300.
          Download the script into a persistent folder mounted at <code>/demo</code>. Inside the image,
          run <code>bash /demo/specforge-first-run.sh check --inside</code>. For the next steps, replace
          <code>check</code> with <code>train</code> and then <code>compare</code>. Keep the same mount for each step.</p>
        <p>For another model, hardware or dataset, use the <a :href="advanced">Advanced Cookbook</a>.
          For inference only, <a :href="withBase('/specbundle.html')">find a pretrained draft</a>.</p>
      </details>
    </section>

    <div class="guide">
      <aside>
        <nav aria-label="First run steps">
          <button v-for="(s, i) in steps" :key="s.action" :aria-current="step === i ? 'step' : undefined" @click="show(i)">
            <span>{{ i + 1 }}</span><strong>{{ s.short }}<small>{{ s.hint }}</small></strong>
          </button>
        </nav>
        <a :href="advanced">Advanced Cookbook →</a>
      </aside>
      <article :key="step">
        <div class="label">Step {{ step + 1 }} of 3 &nbsp; / &nbsp; {{ step ? 'Same server folder' : 'Server terminal' }}</div>
        <h2 ref="heading" tabindex="-1">{{ steps[step].title }}</h2>
        <template v-if="step === 0">
          <p>Open Bash in an empty folder on the GPU server. Paste the setup command there.
            It saves a script, pulls <code>lmsysorg/specforge:v0.3.0</code> and checks your GPUs, sample data and launch plan.</p>
          <div class="actions">
            <button class="primary" @click="copy(setup)">Copy setup &amp; check</button>
            <button class="link" @click="dialog?.showModal()">View script</button>
            <a :href="download" download="specforge-first-run.sh">Download .sh</a>
          </div>
          <p class="cost">Allow about 17 GB for the compressed image, 8 MB for data and another 16.4 GB for model weights
            in step 2. On four GB300 GPUs the checkpoint used about 14 GiB and the export used 2 GiB.
            Leave extra space for unpacking and caches. Mooncake uses a 32 GiB host memory pool.</p>
        </template>
        <template v-else>
          <p v-if="step === 1">Keep all GPUs free and leave the terminal open. The script checks again, downloads Qwen,
            trains a draft and exports the step 50 checkpoint for SGLang. The first model load can take a while.</p>
          <p v-else>Use GPU 0 in a new container. The script loads your last successful export and runs the same
            eight GSM8K questions with Qwen alone and with the draft, one request at a time.</p>
          <div class="command">
            <code>bash specforge-first-run.sh {{ steps[step].action }}</code>
            <button @click="copy('bash specforge-first-run.sh ' + steps[step].action)">Copy</button>
          </div>
          <p v-if="step === 1">Check the logs every 10 steps. Loss should be a finite number. Stop if you see NaN or Inf.</p>
          <details v-if="step === 1">
            <summary>Nothing after the download bar?</summary>
            <p>The first launch can be quiet for several minutes while SGLang loads weights and tunes GPU kernels.
              In a second terminal on the host, open the <code>specforge-demo/run-…</code> folder printed after
              <code>This attempt uses</code>. Once the capture server starts, follow its log here.</p>
            <div class="command"><code>tail -f control/logs/capture-server-0.log</code>
              <button @click="copy('tail -f control/logs/capture-server-0.log')">Copy</button>
            </div>
            <p>Shard loading and tuning messages show progress. Ctrl+C in this second terminal stops following the log.
              Leave the training terminal open.</p>
          </details>
        </template>
        <span role="status">{{ status }}</span>
        <div class="result">
          <strong>Look for <code>{{ steps[step].marker }}</code></strong>
          <p v-if="step === 0">GPU 0 runs Qwen. GPUs 1–3 or 1–7 train the draft. The script checks 2,000 sample rows and
            skips answers with long repeated passages at the end. Training starts in step 2.</p>
          <p v-else-if="step === 1">Your draft stays on the host in <code>specforge-demo/latest/draft/</code> after Docker exits.
            You can stop here or try it in step 3.</p>
          <p v-else>Both rows should have 8 completions and 0 failures. Divide draft tokens per second by baseline tokens per second.
            Below 1× means slower. A 50-step draft tests the workflow. Measure speed again after full training on representative tasks.</p>
        </div>
        <details v-if="step === 0">
          <summary>I downloaded the file or need to retry</summary>
          <p>Keep the file on your server. Setup avoids overwriting an existing script. Run this from its folder.</p>
          <div class="command"><code>bash specforge-first-run.sh check</code>
            <button @click="copy('bash specforge-first-run.sh check')">Copy</button>
          </div>
        </details>
        <details>
          <summary>{{ ['The check failed', 'Training stopped or I need to retry', 'I got an error or need the report'][step] }}</summary>
          <p v-if="step === 0">Run <code>nvidia-smi</code> and <code>docker info</code>. Check the NVIDIA Container Toolkit,
            disk space, and access to Docker Hub and Hugging Face. Then retry the check.</p>
          <p v-else-if="step === 1">In the printed run folder, check <code>train.log</code>, <code>control/logs/</code>
            and <code>export.log</code>. Check free GPU memory and host RAM. Run train again for a fresh directory.
            Older results stay in place. Only a successful export updates <code>latest</code>.</p>
          <p v-else>Check that GPU 0 is free and port 30000 is available. Find the log and JSON report in
            <code>specforge-demo/latest/compare-*/</code>. Retry from the same folder after fixing the error.</p>
        </details>
        <footer>
          <button v-if="step" class="link" @click="show(step - 1)">← {{ steps[step - 1].short }}</button>
          <button v-if="step < 2" class="primary" @click="show(step + 1)">I saw {{ steps[step].marker }} →</button>
          <a v-else :href="advanced">Choose your own model →</a>
        </footer>
      </article>
    </div>
    <dialog ref="dialog" aria-labelledby="script-title">
      <div class="actions"><h2 id="script-title">Setup and check</h2><button class="link" @click="dialog?.close()">Close</button></div>
      <pre tabindex="0">{{ setup }}</pre>
      <button class="primary" @click="copy(setup)">Copy setup &amp; check</button>
      <p role="status">{{ status }}</p>
    </dialog>
  </div>
</template>

<style scoped>
.first-run {
  --accent: #086bb0;
  --muted: var(--vp-c-text-2);
  --rule: var(--vp-c-divider);
  max-width: 1140px;
  margin: auto;
  padding: 46px 32px 80px;
  line-height: 1.6;
}
:global(.dark .first-run) { --accent: var(--vp-c-brand-1); }
header, .guide { display: grid; align-items: center; gap: 42px; grid-template-columns: 1.25fr 1fr; }
h1, h2 { font-weight: 700; color: var(--vp-c-text-1); letter-spacing: -.035em; line-height: 1.15; }
h1 { font-size: clamp(34px, 4vw, 52px); margin: 12px 0; }
h2 { font-size: 28px; margin: 8px 0 16px; scroll-margin-top: 90px; }
p { color: var(--muted); }
.label { font-size: 12px; letter-spacing: .09em; color: var(--accent); font-weight: 700; text-transform: uppercase; }
a, .link, summary, .command button { cursor: pointer; font-weight: 600; font-size: 14px; color: var(--accent); }
a:hover, .link:hover, summary:hover, .command button:hover { text-decoration: underline; }
figure { font-size: 14px; font-weight: 600; }
.diagram, .chips, figcaption, .actions, .command, footer { display: flex; align-items: center; }
.diagram { justify-content: center; text-align: center; gap: 12px; color: var(--accent); }
.diagram > :first-child { color: var(--vp-c-green-1); }
.diagram > span { font-size: 22px; margin-top: 30px; }
.chips { justify-content: center; gap: 8px; }
.chip {
  display: grid;
  place-items: center;
  width: 38px;
  height: 52px;
  margin: 10px auto 0;
  border: 1px solid;
  border-radius: 6px;
  background: color-mix(in srgb, currentColor 9%, transparent);
  box-shadow: inset 0 0 0 5px var(--vp-c-bg), inset 0 0 0 6px color-mix(in srgb, currentColor 35%, transparent);
}
figcaption { gap: 6px; color: var(--muted); font-size: 13px; justify-content: center; margin-top: 14px; }
figcaption button { padding: 3px 8px; border-radius: 6px; }
[aria-pressed="true"], nav [aria-current] { background: var(--vp-c-brand-soft); color: var(--accent); }
.fit { margin: 28px 0; padding: 16px 22px; border-radius: 10px; background: var(--vp-c-bg-soft); font-size: 15px; }
.fit strong { color: var(--vp-c-text-1); }
.fit details { margin-top: 4px; }
.guide { grid-template-columns: 218px minmax(0, 1fr); align-items: start; }
nav { display: flex; flex-direction: column; gap: 6px; margin-bottom: 22px; }
nav button { display: flex; text-align: left; gap: 12px; align-items: center; padding: 12px 16px; border-radius: 10px; }
nav button:hover { background: var(--vp-c-default-soft); }
nav span { display: grid; place-items: center; width: 28px; height: 28px; border: 1px solid var(--rule); border-radius: 50%; font-weight: 600; }
nav [aria-current] span, .primary { background: #086bb0; color: white; border-color: transparent; }
nav small { display: block; font-weight: 400; color: var(--muted); }
aside a { margin-left: 16px; }
article { padding: 24px 28px; border: 1px solid var(--rule); border-radius: 14px; overflow-wrap: anywhere; }
code { font-size: .9em; }
.actions, footer { gap: 20px; flex-wrap: wrap; margin: 18px 0 12px; }
.primary { font-weight: 600; font-size: 14px; padding: 10px 18px; border-radius: 8px; }
.primary:hover { background: #07568e; }
.command, pre { background: var(--vp-c-bg-soft); padding: 14px 16px; border-radius: 9px; margin: 16px 0; }
.command { gap: 10px; justify-content: space-between; }
.cost, [role="status"] { font-size: 14px; }
.result { margin: 18px 0; border-left: 3px solid var(--vp-c-green-1); padding: 12px 16px; background: var(--vp-c-green-soft); font-size: 15px; }
.result strong { color: var(--vp-c-green-1); }
details { margin-top: 10px; }
details p { margin-top: 6px; font-size: 14px; }
footer { border-top: 1px solid var(--rule); padding-top: 18px; justify-content: space-between; margin-bottom: 0; }
footer .primary { margin-left: auto; }
dialog { width: min(840px, 95vw); border-radius: 12px; margin: auto; padding: 18px 24px; background: var(--vp-c-bg); color: var(--vp-c-text-1); }
dialog::backdrop { background: #071e3166; }
dialog .actions { justify-content: space-between; margin: 0; }
pre { font-size: 13px; overflow: auto; max-height: 55vh; }
@media (max-width: 940px) {
  header, .guide { grid-template-columns: minmax(0, 1fr); gap: 18px; }
  .first-run { padding: 28px 18px 54px; }
  .fit { margin: 18px 0; }
  nav { flex-direction: row; margin-bottom: 4px; }
  nav button { flex: 1; justify-content: center; padding: 10px 2px; gap: 6px; font-size: 14px; }
  nav small { display: none; }
  article { padding: 18px; }
}
@media (max-width: 500px) {
  .chip { width: 24px; height: 36px; box-shadow: none; }
  .diagram { font-size: 12px; gap: 4px; }
  .chips { gap: 4px; }
  nav span { width: 20px; height: 20px; font-size: 12px; }
  .actions { gap: 12px; }
}
</style>
