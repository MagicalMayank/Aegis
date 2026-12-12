<script lang="ts">
  import DriftChart from '$lib/components/DriftChart.svelte';
  import SHAPForcePlot from '$lib/components/SHAPForcePlot.svelte';
  import { toasts } from '$lib/stores/toast';
  import { apiFetch, threatBadgeClass } from '$lib/utils/api';

  let userId = $state('usr_00042');
  let merchantId = $state('m_0012');
  let merchantCategory = $state('electronics');
  let amount = $state(1450);
  let hour = $state(3);
  let latitude = $state(51.5074);
  let longitude = $state(-0.1278);
  let deviceId = $state('dev_ato_unknown');
  let isCardPresent = $state(0);
  let computeCounterfactuals = $state(true);

  let running = $state(false);
  let result = $state<any>(null);

  async function evaluateWhatIf() {
    running = true;
    try {
      const ts = new Date();
      ts.setUTCHours(hour, 15, 0, 0);
      result = await apiFetch(`/api/v1/explain/what-if?include_counterfactuals=${computeCounterfactuals}`, {
        method: 'POST',
        body: JSON.stringify({
          user_id: userId,
          merchant_id: merchantId,
          merchant_category: merchantCategory,
          amount: Number(amount),
          timestamp: ts.toISOString(),
          latitude: Number(latitude),
          longitude: Number(longitude),
          device_id: deviceId,
          is_card_present: Number(isCardPresent)
        })
      });
    } catch (e) {
      toasts.push(`What-If scoring failed: ${(e as Error).message}`, 'error');
    } finally {
      running = false;
    }
  }

  const sensitivitySeries = $derived.by(() => {
    const pts = result?.amount_sensitivity || [];
    return [
      {
        name: 'Fraud Probability vs. Amount ($)',
        color: '#8B5CF6',
        points: pts.map((p: any) => ({ x: p.amount, y: Number(p.fraud_probability) }))
      }
    ];
  });
</script>

<div class="space-y-6">
  <div>
    <h1>What-If Simulator</h1>
    <p class="text-sm text-[#94A3B8] mt-1">
      Probe model decisions, inspect local TreeSHAP attributions, and compute DiCE counterfactual recourse
    </p>
  </div>

  <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
    <div class="lg:col-span-4 aegis-card p-5 space-y-4">
      <h3>Transaction Scenario</h3>

      <div class="space-y-3 text-xs">
        <label class="block">
          <span class="text-[#94A3B8]">User ID</span>
          <input bind:value={userId} class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white font-mono" />
        </label>
        <label class="block">
          <span class="text-[#94A3B8]">Merchant ID</span>
          <input bind:value={merchantId} class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white font-mono" />
        </label>
        <label class="block">
          <span class="text-[#94A3B8]">Merchant Category</span>
          <select bind:value={merchantCategory} class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white">
            <option value="electronics">electronics</option>
            <option value="digital_goods">digital_goods</option>
            <option value="money_transfer">money_transfer</option>
            <option value="travel">travel</option>
            <option value="ecommerce_retail">ecommerce_retail</option>
            <option value="grocery">grocery</option>
            <option value="dining">dining</option>
          </select>
        </label>
        <label class="block">
          <span class="text-[#94A3B8]">Amount ($): {amount}</span>
          <input type="range" min="10" max="5000" step="10" bind:value={amount} class="mt-1 w-full accent-[#8B5CF6]" />
        </label>
        <label class="block">
          <span class="text-[#94A3B8]">UTC Hour: {hour}:00</span>
          <input type="range" min="0" max="23" step="1" bind:value={hour} class="mt-1 w-full accent-[#8B5CF6]" />
        </label>
        <div class="grid grid-cols-2 gap-2">
          <label class="block">
            <span class="text-[#94A3B8]">Latitude</span>
            <input type="number" step="0.1" bind:value={latitude} class="mt-1 w-full px-2 py-1.5 rounded bg-abyss border border-white/10 text-white font-mono" />
          </label>
          <label class="block">
            <span class="text-[#94A3B8]">Longitude</span>
            <input type="number" step="0.1" bind:value={longitude} class="mt-1 w-full px-2 py-1.5 rounded bg-abyss border border-white/10 text-white font-mono" />
          </label>
        </div>
        <label class="block">
          <span class="text-[#94A3B8]">Device ID</span>
          <input bind:value={deviceId} class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white font-mono" />
        </label>
        <label class="flex items-center gap-2 text-[#94A3B8]">
          <input type="checkbox" bind:checked={computeCounterfactuals} class="accent-[#8B5CF6]" />
          Generate DiCE Counterfactuals
        </label>
      </div>

      <button
        type="button"
        disabled={running}
        onclick={evaluateWhatIf}
        class="aegis-btn w-full py-2.5 rounded-lg bg-violet hover:bg-violet-dark text-sm font-medium text-white shadow-violetGlow disabled:opacity-50"
      >
        {running ? 'Evaluating...' : 'Simulate Transaction Risk'}
      </button>
    </div>

    <div class="lg:col-span-8 space-y-5">
      {#if result}
        <div class="aegis-card p-5 flex flex-wrap items-center justify-between gap-4">
          <div>
            <div class="metric-label">Predicted Fraud Probability</div>
            <div class="metric-value text-white mt-1">{(result.fraud_probability * 100).toFixed(2)}%</div>
          </div>
          <span class={`text-sm font-mono px-3 py-1.5 rounded-lg border ${threatBadgeClass(result.risk_level)}`}>
            {result.risk_level}
          </span>
        </div>

        <div class="aegis-card p-5 space-y-2">
          <h3>Natural-Language Explanation</h3>
          <p class="text-sm text-[#F8FAFC]">{result.natural_language_explanation}</p>
        </div>

        <SHAPForcePlot
          baseValue={result.shap?.base_value ?? 0}
          predictionProb={result.fraud_probability ?? 0}
          contributions={result.shap?.contributions ?? []}
        />

        {#if result.counterfactuals?.counterfactuals?.length}
          <div class="aegis-card p-5 space-y-3">
            <h3>DiCE Counterfactual Recourse ("Minimal Flip")</h3>
            <div class="space-y-2">
              {#each result.counterfactuals.counterfactuals as cf}
                <div class="p-3 rounded-lg bg-abyss border border-violet/30 text-xs text-[#F8FAFC]">
                  {cf.summary}
                </div>
              {/each}
            </div>
          </div>
        {/if}

        <DriftChart title="Sensitivity / Partial Dependence (Amount Sweep)" series={sensitivitySeries} yLabel="Risk Prob" />
      {:else}
        <div class="aegis-card p-10 text-center text-sm text-[#64748B]">
          Configure transaction attributes on the left and click <span class="text-[#A78BFA]">Simulate Transaction Risk</span> to inspect SHAP forces, natural-language reasoning, counterfactual recourse, and sensitivity curves.
        </div>
      {/if}
    </div>
  </div>
</div>
