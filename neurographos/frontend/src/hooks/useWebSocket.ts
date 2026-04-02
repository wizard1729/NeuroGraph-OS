import { useEffect, useRef, useState } from "react";

type StreamMessage = {
  timestamp: number;
  adjacency: number[][];
};

export function useWebSocket(url: string) {
  const socketRef = useRef<WebSocket | null>(null);
  const [messages, setMessages] = useState<StreamMessage[]>([]);

  useEffect(() => {
    const socket = new WebSocket(url);
    socketRef.current = socket;
    socket.onmessage = (event) => {
      const payload = JSON.parse(event.data) as StreamMessage;
      setMessages((current) => [...current.slice(-299), payload]);
    };
    return () => socket.close();
  }, [url]);

  return { messages, latest: messages[messages.length - 1] ?? null };
}
