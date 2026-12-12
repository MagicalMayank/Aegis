<script lang="ts">
  import { onMount } from 'svelte';
  import { toasts } from '$lib/stores/toast';
  import { apiFetch } from '$lib/utils/api';

  let settings = $state({
    risk_cutoff: 0.55,
    tp_benefit: 500,
    fp_cost: 15,
    fn_cost: 500,
    slack_webhook_url: '',
    email_webhook: '',
    alert_batch_minutes: 5,
    champion_version: 'blending_ensemble',
    ab_challenger_pct: 10,
    retraining_schedule: '0 2 * * 0'
  });

  let saving = $state(false);

  onMount(async () => {
    try {
      settings = await apiFetch('/api/v1/settings');
    } catch {
      toasts.push('Loaded local default settings (API offline)', 'warning');
    }
  });

  async function saveSettings() {
    saving = true;
    try {
      settings = await apiFetch('/api/v1/settings', {
        method: 'PUT',
        body: JSON.stringify(settings)
      });
      toasts.push('Platform configuration saved and active threshold updated', 'success');
    } catch (e) {
      toasts.push(`Failed to save settings: ${(e as Error).message}`, 'error');
    } finally {
      saving = false;
    }
  }
</script>

<div class="space-y-6 max-w-4xl">
  <div>
    <h1>Settings</h1>
    <p class="text-sm text-[#94A3B8] mt-1">
      Decision thresholds, cost matrix, webhook alert batching, A/B routing, and automated retraining
    </p>
  </div>

  <div class="aegis-card p-6 space-y-6">
    <div class="space-y-2">
      <div class="flex justify-between text-sm">
        <span class="font-medium">Risk Cutoff Threshold</span>
        <span class="font-mono text-[#A78BFA]">{Number(settings.risk_cutoff).toFixed(2)}</span>
      </div>
      <input
        type="range"
        min="0.01"
        max="0.99"
        step="0.01"
        bind:value={settings.risk_cutoff}
        class="w-full accent-[#8B5CF6]"
      />
      <p class="text-xs text-[#64748B]">Transactions scoring above this probability are flagged for analyst review or automatic block.</p>
    </div>

    <div class="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
      <label class="block">
        <span class="text-[#94A3B8]">True Positive Benefit ($ saved)</span>
        <input type="number" bind:value={settings.tp_benefit} class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white font-mono" />
      </label>
      <label class="block">
        <span class="text-[#94A3B8]">False Positive Cost ($ friction)</span>
        <input type="number" bind:value={settings.fp_cost} class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white font-mono" />
      </label>
      <label class="block">
        <span class="text-[#94A3B8]">False Negative Cost ($ loss)</span>
        <input type="number" bind:value={settings.fn_cost} class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white font-mono" />
      </label>
    </div>

    <div class="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
      <label class="block">
        <span class="text-[#94A3B8]">Slack Webhook URL</span>
        <input bind:value={settings.slack_webhook_url} placeholder="https://hooks.slack.com/services/..." class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white font-mono" />
      </label>
      <label class="block">
        <span class="text-[#94A3B8]">Email Alert Endpoint / Distribution</span>
        <input bind:value={settings.email_webhook} placeholder="soc-alerts@bank.example" class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white font-mono" />
      </label>
    </div>

    <div class="grid grid-cols-1 sm:grid-cols-4 gap-4 text-xs">
      <label class="block">
        <span class="text-[#94A3B8]">Alert Batch Window (min)</span>
        <input type="number" min="1" max="60" bind:value={settings.alert_batch_minutes} class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white font-mono" />
      </label>
      <label class="block">
        <span class="text-[#94A3B8]">Active Champion Model</span>
        <select bind:value={settings.champion_version} class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white font-mono">
          <option value="blending_ensemble">blending_ensemble</option>
          <option value="catboost">catboost</option>
          <option value="xgboost">xgboost</option>
          <option value="lightgbm">lightgbm</option>
          <option value="stacking_ensemble">stacking_ensemble</option>
        </select>
      </label>
      <label class="block">
        <span class="text-[#94A3B8]">A/B Challenger Traffic (%)</span>
        <input type="number" min="0" max="50" bind:value={settings.ab_challenger_pct} class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white font-mono" />
      </label>
      <label class="block">
        <span class="text-[#94A3B8]">Retrain Cron Schedule</span>
        <input bind:value={settings.retraining_schedule} class="mt-1 w-full px-3 py-2 rounded bg-abyss border border-white/10 text-white font-mono" />
      </label>
    </div>

    <div class="pt-2">
      <button
        type="button"
        disabled={saving}
        onclick={saveSettings}
        class="aegis-btn px-6 py-2.5 rounded-lg bg-violet hover:bg-violet-dark text-sm font-medium text-white shadow-violetGlow disabled:opacity-50"
      >
        {saving ? 'Saving...' : 'Save Configuration'}
      </button>
    </div>
  </div>
</div>
