<script lang="ts">
  interface Props {
    severity?: 'critical' | 'high' | 'medium' | 'info';
    title: string;
    message: string;
  }

  let { severity = 'info', title, message }: Props = $props();

  const styleMap = {
    critical: 'border-[#EF4444]/50 bg-[#EF4444]/10 text-[#FCA5A5]',
    high: 'border-[#F97316]/50 bg-[#F97316]/10 text-[#FDBA74]',
    medium: 'border-[#EAB308]/50 bg-[#EAB308]/10 text-[#FDE047]',
    info: 'border-violet/40 bg-violet/10 text-[#C4B5FD]'
  };
</script>

<div class={`rounded-xl border px-4 py-3 flex items-start justify-between gap-3 ${styleMap[severity]}`}>
  <div>
    <div class="text-sm font-semibold">{title}</div>
    <div class="text-xs opacity-90 mt-0.5">{message}</div>
  </div>
</div>
