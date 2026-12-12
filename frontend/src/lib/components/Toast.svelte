<script lang="ts">
  import { toasts } from '$lib/stores/toast';
</script>

<div class="fixed bottom-5 right-5 z-50 space-y-2 max-w-sm">
  {#each $toasts as t (t.id)}
    <div class="aegis-card px-4 py-3 bg-elevated border border-violet/50 shadow-violetGlow flex items-center justify-between gap-3 text-sm">
      <span class="text-[#F8FAFC]">{t.title}</span>
      <button
        type="button"
        onclick={() => toasts.dismiss(t.id)}
        class="text-xs text-[#94A3B8] hover:text-white"
      >
        ✕
      </button>
    </div>
  {/each}
</div>
