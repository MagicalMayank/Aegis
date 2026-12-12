<script lang="ts">
  import { onMount } from 'svelte';
  import AlertBanner from '$lib/components/AlertBanner.svelte';
  import DriftChart from '$lib/components/DriftChart.svelte';
  import MetricCard from '$lib/components/MetricCard.svelte';
  import { toasts } from '$lib/stores/toast';
  import { apiFetch, formatUSD } from '$lib/utils/api';

  let perf = $state<any>(null);
  let drift = $state<any>(null);
  let loading = $state(true);

  async function loadMonitor() {
    loading = true;
    try {
      const [p, d] = await Promise.all([
        apiFetch<any>('/api/v1/monitor/performance'),
        apiFetch<any>('/api/v1/monitor/drift')
      ]);
      perf = p;
      drift = d;
    } catch (e) {
      toasts.push(`Failed to load monitor telemetry: ${(e as Error).message}`, 'error');
    } finally {
      loading = false;
    }
  }

  const rollingSeries = $derived.by(() => {
    const rows = perf?.rolling_series || [];
    return [
      {
        name: 'Rolling PR-AUC',
        color: '#8B5CF6',
        points: rows.map((r: any, i: number) => ({ x: i, y: Number(r.pr_auc ?? 0) }))
      },
      {
        name: 'Precision @ 1% FPR',
        color: '#22C55E',
        points: rows.map((r: any, i: number) => ({ x: i, y: Number(r.precision_at_1pct_fpr ?? 0) }))
      },
      {
        name: 'Calibration ECE',
        color: '#F97316',
        points: rows.map((r: any, i: number) => ({ x: i, y: Number(r.ece ?? 0) }))
      }
    ];
  });

  function psiCellBg(psi: number): string {
    if (psi > 0.25) return 'bg-[#EF4444]/25 text-[#FCA5A5] border-[#EF4444]/50';
    if (psi > 0.1) return 'bg-[#EAB308]/20 text-[#FDE047] border-[#EAB308]/40';
    return 'bg-[#22C55E]/15 text-[#86EFAC] border-[#22C55E]/30';
  }

  onMount(loadMonitor);
</script>

<div class="space-y-6">
  <div class="flex flex-wrap items-center justify-between gap-4">
    <div>
      <h1>Model Monitor</h1>
      <p class="text-sm text-[#94A3B8] mt-1">
        Rolling PR-AUC, feature PSI heatmap, Champion vs. Challenger A/B, and SHAP importance drift
      </p>
    </div>
    <button
      type="button"
      onclick={loadMonitor}
      class="aegis-btn px-4 py-2 rounded-lg bg-violet hover:bg-violet-dark text-sm font-medium text-white"
    >
      {loading ? 'Refreshing...' : 'Recompute Telemetry'}
    </button>
  </div>

  {#if drift?.retrain_recommended}
    <AlertBanner
      severity="critical"
      title="Retraining Recommended"
      message={drift.summary}
    />
  {:else if drift}
    <AlertBanner
      severity="info"
      title="Distribution Stability Nominal"
      message={drift.summary}
    />
  {/if}

  {#if perf && drift}
    <div class="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
      <MetricCard label="Health Score" value={perf.health_score ?? 98} decimals={1} suffix="/100" />
      <MetricCard
        label="Champion PR-AUC"
        value={perf.champion_metrics?.pr_auc ?? 0.98}
        decimals={3}
        accent="#22C55E"
      />
      <MetricCard label="Max Feature PSI" value={drift.max_psi ?? 0} decimals={3} delta="Alert > 0.25" accent="#F97316" />
      <MetricCard
        label="Calibration ECE"
        value={perf.champion_metrics?.ece ?? 0.001}
        decimals={4}
        delta="Target < 0.05"
        accent="#3B82F6"
      />
    </div>

    <DriftChart title="Rolling Performance & Calibration Drift" series={rollingSeries} yLabel="Score" />

    <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
      <div class="lg:col-span-7 aegis-card p-5 space-y-4">
        <div class="flex items-center justify-between">
          <h3>Feature PSI & KL Divergence Heatmap</h3>
          <span class="text-xs font-mono text-[#94A3B8]">Top 15 monitored features</span>
        </div>
        <div class="grid grid-cols-1 sm:grid-cols-2 gap-2.5 max-h-[340px] overflow-y-auto pr-1">
          {#each (drift.features || []).slice(0, 16) as f}
            <div class={`p-3 rounded-lg border text-xs flex items-center justify-between gap-2 ${psiCellBg(f.psi)}`}>
              <div class="min-w-0">
                <div class="font-mono font-semibold truncate">{f.feature}</div>
                <div class="opacity-80 font-mono text-[11px]">KL {Number(f.kl_divergence).toFixed(3)} · JSD {Number(f.js_divergence).toFixed(3)}</div>
              </div>
              <div class="font-mono font-bold text-sm shrink-0">PSI {Number(f.psi).toFixed(3)}</div>
            </div>
          {/each}
        </div>
      </div>

      <div class="lg:col-span-5 aegis-card p-5 space-y-4">
        <h3>SHAP Feature Importance Drift</h3>
        <p class="text-xs text-[#64748B]">Early baseline vs. recent window mean(|SHAP|)</p>
        <div class="space-y-3">
          {#each (perf.shap_importance_drift || []).slice(0, 8) as s}
            {@const maxVal = Math.max(0.05, Number(s.mean_abs_shap_early), Number(s.mean_abs_shap_recent))}
            <div class="space-y-1 text-xs">
              <div class="flex justify-between font-mono text-[#F8FAFC]">
                <span class="truncate">{s.feature}</span>
                <span class="text-[#94A3B8]">
                  {Number(s.mean_abs_shap_early).toFixed(2)} → {Number(s.mean_abs_shap_recent).toFixed(2)}
                </span>
              </div>
              <div class="h-2 bg-abyss rounded overflow-hidden flex gap-0.5">
                <div class="h-full bg-[#64748B]" style="width: {(Number(s.mean_abs_shap_early) / maxVal) * 50}%"></div>
                <div class="h-full bg-violet" style="width: {(Number(s.mean_abs_shap_recent) / maxVal) * 50}%"></div>
              </div>
            </div>
          {/each}
        </div>
      </div>
    </div>

    <div class="aegis-card p-5 space-y-3">
      <h3>Champion vs. Challenger Leaderboard</h3>
      <div class="overflow-x-auto">
        <table class="w-full text-left text-xs">
          <thead class="bg-abyss text-[#94A3B8] uppercase tracking-wider border-b border-white/10">
            <tr>
              <th class="p-3">Model</th>
              <th class="p-3">Tier</th>
              <th class="p-3">PR-AUC</th>
              <th class="p-3">P@1% FPR</th>
              <th class="p-3">ECE</th>
              <th class="p-3">Net Savings</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-white/5 font-mono">
            {#each perf.leaderboard || [] as row}
              <tr class={row.model === perf.champion_model ? 'bg-violet/10' : ''}>
                <td class="p-3 text-[#F8FAFC] font-semibold">
                  {row.model}
                  {#if row.model === perf.champion_model}
                    <span class="ml-2 text-[10px] px-1.5 py-0.5 rounded bg-violet/30 text-[#C4B5FD]">CHAMPION</span>
                  {/if}
                </td>
                <td class="p-3 text-[#94A3B8]">{row.tier}</td>
                <td class="p-3 text-[#22C55E]">{Number(row.pr_auc).toFixed(4)}</td>
                <td class="p-3 text-[#F8FAFC]">{Number(row.precision_at_1pct_fpr).toFixed(4)}</td>
                <td class="p-3 text-[#94A3B8]">{Number(row.ece).toFixed(5)}</td>
                <td class="p-3 text-[#A78BFA]">{formatUSD(Number(row.cost_savings))}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    </div>
  {/if}
</div>
