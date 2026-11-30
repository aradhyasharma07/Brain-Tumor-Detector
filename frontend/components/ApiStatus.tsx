
"use client";

import React, { useEffect, useState } from "react";
import { checkBackendHealth } from "@/lib/api";

type ApiConnectionStatus =
  | "connecting"
  | "starting"
  | "online"
  | "offline";

const STARTUP_RETRY_INTERVAL = 5000;
const NORMAL_CHECK_INTERVAL = 15000;
const STARTUP_TIMEOUT = 120000;
const REQUEST_TIMEOUT = 15000;

export default function ApiStatus() {
  const [status, setStatus] =
    useState<ApiConnectionStatus>("connecting");

  const [retryKey, setRetryKey] = useState(0);

  useEffect(() => {
    let mounted = true;
    let retryTimer: ReturnType<typeof setTimeout>;

    let startupTime = Date.now();
    let wasOnline = false;

    const controller = new AbortController();

    setStatus("connecting");

    const checkHealth = async () => {
      const online = await checkBackendHealth(
        REQUEST_TIMEOUT,
        controller.signal
      );

      if (!mounted) return;

      if (online) {
        wasOnline = true;
        setStatus("online");

        retryTimer = setTimeout(
          checkHealth,
          NORMAL_CHECK_INTERVAL
        );

        return;
      }

      if (wasOnline) {
        wasOnline = false;
        startupTime = Date.now();
      }

      const elapsedTime = Date.now() - startupTime;

      if (elapsedTime < STARTUP_TIMEOUT) {
        setStatus("starting");

        retryTimer = setTimeout(
          checkHealth,
          STARTUP_RETRY_INTERVAL
        );
      } else {
        setStatus("offline");

        retryTimer = setTimeout(
          checkHealth,
          NORMAL_CHECK_INTERVAL
        );
      }
    };

    checkHealth();

    return () => {
      mounted = false;
      controller.abort();
      clearTimeout(retryTimer);
    };
  }, [retryKey]);

  const isWaiting =
    status === "connecting" || status === "starting";

  return (
    <div
      className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-[#131A2A] border border-[#263245] text-xs font-mono transition-colors shadow-sm"
      role="status"
      aria-live="polite"
      title={
        status === "starting"
          ? "The inference server may be waking up. Retrying automatically."
          : status === "offline"
          ? "Unable to connect to the inference server."
          : "Inference server connection status"
      }
    >
      <span className="relative flex h-2 w-2">
        {status === "online" && (
          <>
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#22C55E] opacity-75 motion-reduce:hidden" />

            <span className="relative inline-flex rounded-full h-2 w-2 bg-[#22C55E]" />
          </>
        )}

        {status === "offline" && (
          <span className="relative inline-flex rounded-full h-2 w-2 bg-[#EF4444]" />
        )}

        {isWaiting && (
          <span className="relative inline-flex rounded-full h-2 w-2 bg-[#F59E0B] animate-pulse motion-reduce:animate-none" />
        )}
      </span>

      <span className="text-[11px] font-medium">
        {status === "connecting" && (
          <span className="text-[#F59E0B]">
            Connecting...
          </span>
        )}

        {status === "starting" && (
          <span className="text-[#F59E0B]">
            Backend Starting...
          </span>
        )}

        {status === "online" && (
          <span className="text-[#22C55E]">
            Inference API Online
          </span>
        )}

        {status === "offline" && (
          <span className="text-[#EF4444]">
            Inference API Offline
          </span>
        )}
      </span>

      {status === "offline" && (
        <button
          type="button"
          onClick={() => setRetryKey((key) => key + 1)}
          className="ml-1 text-[10px] text-[#94A3B8] hover:text-white transition-colors underline"
          aria-label="Retry inference API connection"
        >
          Retry
        </button>
      )}
    </div>
  );
}
