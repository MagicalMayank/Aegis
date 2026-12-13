import { env } from '$env/dynamic/private';
import type { Config } from '@sveltejs/adapter-vercel';
import type { RequestHandler } from './$types';

export const config: Config = {
  maxDuration: 60
};

function resolveBackendBase(): string {
  const raw =
    env.API_URL ||
    env.VITE_API_URL ||
    (env.VERCEL ? 'https://aegis-iyad.onrender.com' : 'http://127.0.0.1:8000');
  return raw.replace(/\/+$/, '');
}

const proxy: RequestHandler = async ({ params, request, url }) => {
  const base = resolveBackendBase();
  const targetUrl = `${base}/api/${params.path}${url.search}`;

  const headers = new Headers();
  const contentType = request.headers.get('content-type');
  if (contentType) headers.set('content-type', contentType);
  const accept = request.headers.get('accept');
  if (accept) headers.set('accept', accept);

  const method = request.method.toUpperCase();
  const hasBody = method !== 'GET' && method !== 'HEAD';
  const body = hasBody ? await request.arrayBuffer() : undefined;

  try {
    const upstream = await globalThis.fetch(targetUrl, {
      method,
      headers,
      body,
      signal: AbortSignal.timeout(55000)
    });

    const respHeaders = new Headers();
    const upType = upstream.headers.get('content-type');
    if (upType) respHeaders.set('content-type', upType);
    const cacheCtrl = upstream.headers.get('cache-control');
    if (cacheCtrl) respHeaders.set('cache-control', cacheCtrl);

    return new Response(upstream.body, {
      status: upstream.status,
      statusText: upstream.statusText,
      headers: respHeaders
    });
  } catch (err) {
    return new Response(
      JSON.stringify({
        detail: `Upstream API unreachable at ${base}: ${(err as Error).message}`
      }),
      {
        status: 502,
        headers: { 'content-type': 'application/json' }
      }
    );
  }
};

export const GET = proxy;
export const POST = proxy;
export const PUT = proxy;
export const PATCH = proxy;
export const DELETE = proxy;
