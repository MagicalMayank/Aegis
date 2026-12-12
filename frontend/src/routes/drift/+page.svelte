<script lang="ts">
  import { onMount } from 'svelte';
  import AlertBanner from '$lib/components/AlertBanner.svelte';
  import DriftChart from '$lib/components/DriftChart.svelte';
  import MetricCard from '$lib/components/MetricCard.svelte';
  import { toasts } from '$lib/stores/toast';
  import { apiFetch } from '$lib/utils/api';

  let scenario = $state<'sudden' | 'gradual' | 'adversarial' | 'seasonal'>('sudden');
  let magnitude = $state(0.75);
  let days = $state(45);
  let strategy = $state('triggered_retrain');
  let running = $state(false);

  let simResult = $state<any>(null);
  let benchmarkRows = $state<any[]>([]);

  async function runSimulation() {
    running = true;
    try {
      simResult = await apiFetch('/api/v1/simulate/drift', {
        method: 'POST',
        body: JSON.stringify({
          scenario,
          magnitude: Number(magnitude),
          days: Number(days),
          adaptation_strategy: strategy
        })
      });
      toasts.push(`Drift simulation complete (${scenario} / ${strategy})`, 'success');
    } catch (e) {
      toasts.push(`Simulation error: ${(e as Error).message}`, 'error');
    } finally {
      running = false;
    }
  }

  onMount(async () => {
    try {
      const perf = await apiFetch<any>('/api/v1/monitor/performance');
      benchmarkRows = perf.adaptation_benchmark || [];
    } catch {
      // ignore if backend offline
    }
  });

  const decaySeries = $derived.by(() => {
    const adapted = simResult?.daily_metrics || [];
    const ctrl = simResult?.static_baseline_metrics || [];
    return [
      {
        name: `Adapted (${simResult?.strategy || strategy})`,
        color: '#22C55E',
        points: adapted.map((r: any) => ({ x: r.day, y: Number(r.pr_auc ?? 0) }))
      },
      {
        name: 'Static Baseline (No Adaptation)',
        color: '#EF4444',
        points: ctrl.map((r: any) => ({ x: r.day, y: Number(r.pr_auc ?? 0) }))
      }
    ];
  });
</script>

<div class="space-y-6">
  <div>
    <h1>Drift Simulator</h1>
    <p class="text-sm text-[#94A3B8] mt-1">
      Interactive concept drift war-gaming: simulate decay curves, detection latency, and adaptation recovery
    </p>
  </div>

  <div class="aegis-card p-5 grid grid-cols-1 md:grid-cols-5 gap-4 items-end">
    <label class="text-xs block">
      <span class="text-[#94A3B8]">Drift Scenario</span>
      <select bind:value={scenario} class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white">
        <option value="sudden">Sudden Regime Swap</option>
        <option value="gradual">Gradual Escalation</option>
        <option value="adversarial">Adversarial Evasion</option>
        <option value="seasonal">Seasonal Cycle</option>
      </select>
    </label>

    <label class="text-xs block">
      <span class="text-[#94A3B8]">Adaptation Strategy</span>
      <select bind:value={strategy} class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white">
        <option value="triggered_retrain">Triggered Retrain (PSI/ADWIN)</option>
        <option value="periodic_retrain">Periodic Rolling Retrain</option>
        <option value="online_learning">Online Learning (River ARF)</option>
        <option value="ensemble_of_experts">Ensemble of Experts</option>
        <option value="adaptive_threshold">Adaptive Threshold</option>
      </select>
    </label>

    <label class="text-xs block">
      <span class="text-[#94A3B8]">Magnitude: {magnitude.toFixed(2)}</span>
      <input type="range" min="0.1" max="1.0" step="0.05" bind:value={magnitude} class="mt-2 w-full accent-[#8B5CF6]" />
    </label>

    <label class="text-xs block">
      <span class="text-[#94A3B8]">Horizon (Days): {days}</span>
      <input type="range" min="20" max="90" step="5" bind:value={days} class="mt-2 w-full accent-[#8B5CF6]" />
    </label>

    <button
      type="button"
      disabled={running}
      onclick={runSimulation}
      class="aegis-btn py-2.5 px-4 rounded-lg bg-violet hover:bg-violet-dark text-sm font-medium text-white shadow-violetGlow disabled:opacity-50"
    >
      {running ? 'Simulating...' : 'Run Simulation'}
    </button>
  </div>

  {#if simResult}
    <div class="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
      <MetricCard label="Baseline PR-AUC" value={simResult.baseline_pr_auc} decimals={3} />
      <MetricCard label="Post-Adaptation PR-AUC" value={simResult.post_adaptation_pr_auc} decimals={3} accent="#22C55E" />
      <MetricCard label="Detection Delay" value={simResult.detection_delay_hours ?? 0} decimals={1} suffix=" hrs" delta="SLA < 24h" accent="#3B82F6" />
      <MetricCard label="Retrain Cycles" value={simResult.retrain_count} accent="#F97316" />
    </div>

    {#if simResult.degradation_pct > 5}
      <AlertBanner
        severity="high"
        title="Net Degradation Exceeded 5% Target"
        message={`Observed ${simResult.degradation_pct}% PR-AUC degradation under ${simResult.strategy}. Consider Triggered Retraining or Ensemble of Experts.`}
      />
    {/if}

    <DriftChart title="PR-AUC Decay & Adaptation Recovery Trajectory" series={decaySeries} yLabel="PR-AUC" height={300} />
  {/if}

  {#if benchmarkRows.length}
    <div class="aegis-card p-5 space-y-3">
      <h3>Pre-Computed 90-Day Strategy Comparison</h3>
      <div class="overflow-x-auto">
        <table class="w-full text-left text-xs">
          <thead class="bg-abyss text-[#94A3B8] uppercase tracking-wider border-b border-white/10">
            <tr>
              <th class="p-3">Scenario</th>
              <th class="p-3">Strategy</th>
              <th class="p-3">Baseline PR-AUC</th>
              <th class="p-3">Min Post-Drift</th>
              <th class="p-3">Post-Adapt PR-AUC</th>
              <th class="p-3">Retention %</th>
              <th class="p-3">Delay (h)</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-white/5 font-mono">
            {#each benchmarkRows as row}
              <tr>
                <td class="p-3 text-[#94A3B8]">{row.scenario}</td>
                <td class="p-3 text-[#F8FAFC] font-semibold">{row.strategy}</td>
                <td class="p-3">{Number(row.baseline_pr_auc).toFixed(4)}</td>
                <td class="p-3 text-[#F97316]">{Number(row.post_drift_min_pr_auc).toFixed(4)}</td>
                <td class="p-3 text-[#22C55E]">{Number(row.post_adaptation_pr_auc).toFixed(4)}</td>
                <td class="p-3 text-[#A78BFA]">{Number(row.pr_auc_retention_pct).toFixed(1)}%</td>
                <td class="p-3">{row.detection_delay_hours ?? '—'}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    </div>
  {/if}
</div>
