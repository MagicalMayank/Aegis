<script lang="ts">
  import type { Snippet } from 'svelte';

  interface Props {
    open: boolean;
    title: string;
    onClose: () => void;
    children: Snippet;
  }

  let { open = false, title = '', onClose, children }: Props = $props();
</script>

{#if open}
  <div class="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-4">
    <div class="aegis-card w-full max-w-3xl max-h-[90vh] overflow-y-auto p-6 bg-surface border border-violet/40">
      <div class="flex items-center justify-between pb-4 border-b border-white/10">
        <h2>{title}</h2>
        <button
          type="button"
          onclick={onClose}
          class="aegis-btn px-3 py-1 rounded bg-elevated text-[#94A3B8] hover:text-white text-sm"
        >
          Close
        </button>
      </div>
      <div class="pt-4">
        {@render children()}
      </div>
    </div>
  </div>
{/if}
