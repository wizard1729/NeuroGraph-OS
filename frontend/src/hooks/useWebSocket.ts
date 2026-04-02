import { useEffect, useRef, useState } from "react";

export interface EEGFrame {
  timestamp: number;
  connectivity: number[][];
  anomaly: boolean;
  z_score: number;
}

export function useWebSocket(url: string): {
  connected: boolean;
  latestFrame: EEGFrame | null;
  frames: EEGFrame[];
} {
  const [connected, setConnected] = useState(false);
  const [latestFrame, setLatestFrame] = useState<EEGFrame | null>(null);
  const [frames, setFrames] = useState<EEGFrame[]>([]);
  const socketRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    const socket = new WebSocket(url);
    socketRef.current = socket;
    socket.onopen = () => setConnected(true);
    socket.onclose = () => setConnected(false);
    socket.onerror = () => setConnected(false);
    socket.onmessage = (event) => {
      const frame = JSON.parse(event.data) as EEGFrame;
      setLatestFrame(frame);
      setFrames((current) => [...current.slice(-299), frame]);
    };
    return () => {
      socket.close();
    };
  }, [url]);

  return { connected, latestFrame, frames };
}

