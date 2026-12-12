<script lang="ts">
  import '../app.css';
  import { page } from '$app/stores';
  import Toast from '$lib/components/Toast.svelte';
  import {
    Activity,
    AlertTriangle,
    Cpu,
    Network,
    Search,
    Settings,
    ShieldAlert,
    Sliders
  } from 'lucide-svelte';

  let { children } = $props();

  const navItems = [
    { href: '/', label: 'Command Center', icon: ShieldAlert },
    { href: '/explorer', label: 'Transaction Explorer', icon: Search },
    { href: '/rings', label: 'Fraud Ring Analyzer', icon: Network },
    { href: '/monitor', label: 'Model Monitor', icon: Activity },
    { href: '/what-if', label: 'What-If Simulator', icon: Sliders },
    { href: '/drift', label: 'Drift Simulator', icon: AlertTriangle },
    { href: '/settings', label: 'Settings', icon: Settings }
  ];
</script>

<div class="min-h-screen flex bg-void text-[#F8FAFC]">
  <aside class="w-64 shrink-0 bg-abyss border-r border-white/10 flex flex-col justify-between p-4">
    <div class="space-y-6">
      <div class="flex items-center gap-3 px-2 pt-1">
        <div class="w-9 h-9 rounded-lg bg-violet/20 border border-violet/50 flex items-center justify-center shadow-violetGlow">
          <Cpu class="w-5 h-5 text-[#A78BFA]" />
        </div>
        <div>
          <div class="font-bold tracking-wide text-lg leading-none">AEGIS</div>
          <div class="text-[11px] font-mono text-[#94A3B8] mt-1">FRAUD INTELLIGENCE</div>
        </div>
      </div>

      <nav class="space-y-1">
        {#each navItems as item}
          {@const active = $page.url.pathname === item.href}
          {@const Icon = item.icon}
          <a
            href={item.href}
            class={`flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition ${
              active
                ? 'bg-violet/20 text-white border border-violet/40 shadow-violetGlow'
                : 'text-[#94A3B8] hover:bg-surface hover:text-white'
            }`}
          >
            <Icon class="w-4 h-4 shrink-0" />
            <span>{item.label}</span>
          </a>
        {/each}
      </nav>
    </div>

    <div class="p-3 rounded-lg bg-surface border border-white/5 text-xs space-y-1">
      <div class="flex items-center justify-between text-[#94A3B8]">
        <span>API Status</span>
        <span class="font-mono text-[#22C55E]">ONLINE</span>
      </div>
      <div class="font-mono text-[11px] text-[#64748B]">Champion: blending_ensemble</div>
    </div>
  </aside>

  <main class="flex-1 min-w-0 p-6 lg:p-8 overflow-y-auto">
    <div class="max-w-7xl mx-auto page-transition">
      {@render children()}
    </div>
  </main>

  <Toast />
</div>
