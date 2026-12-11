import { useState, useEffect, useEffectEvent, useRef, useCallback } from "react";
import { UserButton, useClerk, useUser } from "@clerk/react";
import useApi from "./useApi";
import Chat from "./Chat";
import KnowledgeBase from "./KnowledgeBase";
import LibraryPaperPage from "./LibraryPaperPage";
import Icon, { OpenPaperMark } from "./Icons";
import PublicationPanel, { PublicationSummary } from "./PublicationPanel";
import { pendingPaperStatuses } from "./paperStatus";
import ChatThreadActions, { ChatChangeDialog, ChatShareDialog } from "./ChatThreadActions";
import DeleteConfirmation from "./DeleteConfirmation";
import PaperTrash, { SidebarMore } from "./PaperTrash";
import "./Workspace.css";

const historyDate = new Intl.DateTimeFormat(undefined, { dateStyle: "medium" });
const millisecondsPerDay = 86_400_000;

function workspaceLocation() {
  const query = new URLSearchParams(window.location.search);
  if (query.get("view") !== "library") {
    const threadId = query.get("chat");
    return { page: "chat", threadId: /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(threadId ?? "") ? threadId : null };
  }
  const paperId = query.get("paper");
  return paperId ? { page: "paper", paperId } : { page: "kb" };
}

function workspaceUrl(page, id) {
  const url = new URL(window.location.href);
  if (page === "chat") url.searchParams.delete("view");
  else url.searchParams.set("view", "library");
  if (page === "paper") url.searchParams.set("paper", id);
  else url.searchParams.delete("paper");
  if (page === "chat" && id) url.searchParams.set("chat", id);
  else url.searchParams.delete("chat");
  return url;
}

function localCalendarDay(date) {
  return Date.UTC(date.getFullYear(), date.getMonth(), date.getDate()) / millisecondsPerDay;
}

function updateRun(runs, updated) {
  return [updated, ...runs.filter((run) => run.id !== updated.id)];
}

function hasPublicationResults(run) {
  return run.workflow === "discover" && run.papers.length > 0 &&
    !["queued", "running"].includes(run.status);
}

function shouldOpenPublication(run) {
  return hasPublicationResults(run) && ["awaiting_selection", "complete"].includes(run.status) && !run.selection_ids?.length;
}

export default function App() {
  const [trashOpen, setTrashOpen] = useState(false);
  const [libraryRevision, setLibraryRevision] = useState(0);
  const api = useApi();
  const clerk = useClerk();
  const { user } = useUser();
  const [recentThreads, setRecentThreads] = useState([]);
  const [historyStatus, setHistoryStatus] = useState("loading");
  const [chatId, setChatId] = useState(null);
  const [chatView, setChatView] = useState(0);
  const [initialPaper, setInitialPaper] = useState(null);
  const [messages, setMessages] = useState([]);
  const [streamingReply, setStreamingReply] = useState(null);
  const [sendingMode, setSendingMode] = useState(null);
  const sending = sendingMode !== null;
  const [loadingChat, setLoadingChat] = useState(() => Boolean(workspaceLocation().threadId));
  const [error, setError] = useState("");
  const [researchEnabled, setResearchEnabled] = useState(false);
  const [chatMode, setChatMode] = useState("Quick answer");
  const [activeResearchId, setActiveResearchId] = useState(null);
  const [researchRuns, setResearchRuns] = useState([]);
  const researchRun = researchRuns.find((run) => run.id === activeResearchId);
  const [features, setFeatures] = useState({});
  const [publicationRunId, setPublicationRunId] = useState(null);
  const publicationRun = researchRuns.find((run) => run.id === publicationRunId);
  const [usePublications, setUsePublications] = useState(true);
  const [reviewId, setReviewId] = useState(null);
  const reviewRun = researchRuns.find((run) => run.id === reviewId && hasPublicationResults(run));
  const [reviewDrafts, setReviewDrafts] = useState({});
  const reviewTrigger = useRef(null);
  const selectionVersion = useRef(0);
  const paperVersion = useRef(0);
  const [{ page, paperId }, setLocation] = useState(workspaceLocation);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const historyRef = useRef(null);
  const shareRef = useRef(null);
  const threadListVersion = useRef(0);
  const [threadAction, setThreadAction] = useState(null);

  function openHistory() {
    const dialog = historyRef.current;
    if (dialog && !dialog.open) dialog.showModal();
  }

  function openShare() {
    const dialog = shareRef.current;
    if (dialog && !dialog.open) dialog.showModal();
  }

  const handleWorkspaceShortcut = useEffectEvent((event) => {
    if (event.defaultPrevented || event.isComposing || event.repeat || event.altKey || (!event.ctrlKey && !event.metaKey)) return;
    if (document.querySelector("dialog[open]")) return;
    const key = event.key.toLowerCase();
    if (key === "k" && !event.shiftKey) {
      event.preventDefault();
      openHistory();
    } else if (key === "o" && event.shiftKey) {
      event.preventDefault();
      newChat();
    }
  });

  useEffect(() => {
    window.addEventListener("keydown", handleWorkspaceShortcut);
    return () => window.removeEventListener("keydown", handleWorkspaceShortcut);
  }, []);

  const refreshThreads = useCallback(async (signal) => {
    const version = ++threadListVersion.current;
    const { chats } = await api("/chats", { signal });
    if (version !== threadListVersion.current || signal?.aborted) return;
    setRecentThreads(chats);
    setHistoryStatus("ready");
  }, [api]);

  useEffect(() => {
    const controller = new AbortController();
    // Browser-only legacy chats cannot establish an owner; never auto-import them.
    localStorage.removeItem("chat_messages");
    refreshThreads(controller.signal).catch((failure) => {
      if (failure.name !== "AbortError") setHistoryStatus("error");
    });
    api("/research-runs/config", { signal: controller.signal }).then((config) => {
      setResearchEnabled(config.enabled);
      setFeatures(config);
    }).catch((failure) => {
      if (failure.name !== "AbortError") setError(failure.message);
    });
    return () => controller.abort();
  }, [api, refreshThreads]);

  const runId = researchRun?.id;
  const runStatus = researchRun?.status;
  useEffect(() => {
    if (!runId || (!["queued", "running"].includes(runStatus) && !(runStatus === "waiting_papers" && sending))) return;
    const controller = new AbortController();
    const version = selectionVersion.current;
    let polling = false;
    // Poll status only. Reloading never silently starts another provider call.
    const timer = setInterval(async () => {
      if (polling) return;
      polling = true;
      try {
        const updated = await api(`/research-runs/${runId}`, { signal: controller.signal });
        if (version !== selectionVersion.current || controller.signal.aborted) return;
        if (["complete", "failed", "cancelled", "stopped", "awaiting_selection"].includes(updated.status)) {
          // Let the active request display the final reply when it finishes.
          if (sending) return;
          const [saved] = await Promise.all([api(`/chats/${updated.chat_id}`, { signal: controller.signal }), refreshThreads(controller.signal)]);
          if (version === selectionVersion.current && !controller.signal.aborted) {
            setMessages(saved.messages);
          }
        }
        if (version !== selectionVersion.current || controller.signal.aborted) return;
        setResearchRuns((current) => updateRun(current, updated));
        if (shouldOpenPublication(updated)) setReviewId(updated.id);
      } catch (failure) {
        if (failure.name !== "AbortError" && version === selectionVersion.current) setError(failure.message);
      } finally {
        polling = false;
      }
    }, 1500);
    return () => { clearInterval(timer); controller.abort(); };
  }, [api, refreshThreads, runId, runStatus, sending]);

  const importingRuns = researchRuns.filter((run) => run.workflow === "discover" &&
    (run.status === "importing" || run.papers.some((paper) => pendingPaperStatuses.has(paper.status))))
    .map((run) => run.id).sort().join(",");
  useEffect(() => {
    if (!importingRuns) return;
    const controller = new AbortController();
    const version = selectionVersion.current;
    let polling = false;
    const timer = setInterval(async () => {
      if (polling) return;
      polling = true;
      try {
        const revision = paperVersion.current;
        const updates = await Promise.all(importingRuns.split(",").map((id) =>
          api(`/research-runs/${id}`, { signal: controller.signal })));
        if (version === selectionVersion.current && revision === paperVersion.current && !controller.signal.aborted) {
          const byId = new Map(updates.map((run) => [run.id, run]));
          setResearchRuns((current) => current.map((run) => byId.get(run.id) ?? run));
        }
      } catch (failure) {
        if (failure.name !== "AbortError" && version === selectionVersion.current) setError(failure.message);
      } finally { polling = false; }
    }, 1500);
    return () => { clearInterval(timer); controller.abort(); };
  }, [api, importingRuns]);

  /** Keep activity attached to its turn when the user sends another question. */
  function rememberRun(run) {
    setActiveResearchId(run.id);
    setResearchRuns((current) => updateRun(current, run));
    if (shouldOpenPublication(run)) setReviewId(run.id);
  }

  const restorePage = useEffectEvent(() => {
    const next = workspaceLocation();
    setLocation(next);
    setMobileSidebarOpen(false);
    if (next.page !== "chat" || next.threadId === chatId) return;
    if (next.threadId) void openChat(next.threadId, false);
    else resetChat();
  });

  useEffect(() => {
    restorePage();
    window.addEventListener("popstate", restorePage);
    return () => window.removeEventListener("popstate", restorePage);
  }, []);

  function navigate(destination, id) {
    const url = workspaceUrl(destination, id);
    if (url.href !== window.location.href) window.history.pushState(null, "", url);
    setLocation(workspaceLocation());
    setMobileSidebarOpen(false);
  }

  function openSettings() {
    setMobileSidebarOpen(false);
    clerk.openUserProfile({ appearance: { variables: {
      colorBackground: "#101010",
      colorForeground: "#f5f5f5",
      colorMutedForeground: "#a1a1a1",
      colorInput: "#161616",
      colorInputForeground: "#f5f5f5",
      colorBorder: "#292929",
      colorPrimary: "#f5f5f5",
      colorPrimaryForeground: "#101010",
      colorNeutral: "#ffffff",
    } } });
  }

  function resetChat() {
    setInitialPaper(null);
    selectionVersion.current += 1;
    setChatView((view) => view + 1);
    setChatId(null);
    setMessages([]);
    setStreamingReply(null);
    setSendingMode(null);
    setLoadingChat(false);
    setError("");
    setActiveResearchId(null);
    setPublicationRunId(null);
    setUsePublications(true);
    setReviewId(null);
    setResearchRuns([]);
    setChatMode("Quick answer");
  }

  function newChat() {
    resetChat();
    navigate("chat");
  }

  /** Restore canonical saved messages; ignore stale responses after a thread switch. */
  async function openChat(id, updateUrl = true) {
    setInitialPaper(null);
    const version = ++selectionVersion.current;
    setChatView((view) => view + 1);
    setChatId(id);
    setMessages([]);
    setStreamingReply(null);
    setLoadingChat(true);
    setSendingMode(null);
    setError("");
    setActiveResearchId(null);
    setPublicationRunId(null);
    setUsePublications(true);
    setReviewId(null);
    setResearchRuns([]);
    setChatMode("Quick answer");
    if (updateUrl) navigate("chat", id);
    try {
      const [data, research] = await Promise.all([api(`/chats/${id}`), api(`/research-runs?chat_id=${id}`)]);
      if (version === selectionVersion.current) {
        setMessages(data.messages);
        setActiveResearchId(research.runs[0]?.id ?? null);
        setResearchRuns(research.runs);
        const sourceId = research.runs[0]?.publication_run_id ||
          research.runs.find((run) => run.workflow === "discover" && run.papers.some((paper) => paper.selected))?.id;
        if (sourceId) {
          const source = research.runs.find((run) => run.id === sourceId) ?? await api(`/research-runs/${sourceId}`);
          if (version === selectionVersion.current) {
            setResearchRuns((current) => current.some((run) => run.id === source.id) ? current : [...current, source]);
            if (source.papers.some((paper) => paper.selected)) {
              setPublicationRunId(source.id);
              if (researchEnabled) setChatMode("Research");
            }
          }
        }
      }
    } catch (failure) {
      if (version === selectionVersion.current) setError(failure.message);
    } finally {
      if (version === selectionVersion.current) setLoadingChat(false);
    }
  }

  function receiveReply(version, requestId, { text = "", sources }) {
    if (version !== selectionVersion.current) return;
    setStreamingReply((reply) => {
      const previous = reply?.request_id === requestId ? reply : null;
      return {
        role: "assistant", request_id: requestId,
        text: (previous?.text ?? "") + text,
        sources: sources ?? previous?.sources ?? [],
      };
    });
  }

  async function showSavedMessages(saved, version, finishedResearch) {
    if (version !== selectionVersion.current) return;
    if (finishedResearch?.status === "complete" && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      const answer = saved.messages.find((message) =>
        message.role === "assistant" && message.request_id === finishedResearch.request_id);
      const characters = Array.from(answer?.text ?? "");
      const chunkSize = Math.max(5, Math.ceil(characters.length / 80));
      for (let start = 0; start + chunkSize < characters.length && !document.hidden; start += chunkSize) {
        if (version !== selectionVersion.current) return;
        receiveReply(version, answer.request_id, { text: characters.slice(start, start + chunkSize).join(""), sources: answer.sources });
        await new Promise((resolve) => setTimeout(resolve, 32));
      }
    }
    if (version === selectionVersion.current) setMessages(saved.messages);
  }

  /** Persist turns on the server; local state is only an optimistic display. */
  async function sendQuestion(question, documentIds, mode, findPapers = false) {
    if (sending || loadingChat) return;
    const version = selectionVersion.current;
    const requestId = crypto.randomUUID();
    setMessages((current) => [...current, { role: "user", text: question, request_id: requestId, created_at: new Date().toISOString() }]);
    setSendingMode(mode);
    setError("");
    setActiveResearchId(null);
    let targetId = chatId;
    try {
      if (!targetId) {
        const created = await api("/chats", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title: question.slice(0, 100) }) });
        targetId = created.id;
        if (version !== selectionVersion.current) return;
        setChatId(targetId);
        if (workspaceLocation().page === "chat") navigate("chat", targetId);
      }
      const body = { query: question, chat_id: targetId, request_id: requestId, document_ids: findPapers ? null : documentIds, workflow: findPapers ? "discover" : "auto" };
      if (!findPapers && documentIds == null && usePublications && publicationRun?.papers.some((paper) => paper.selected)) {
        body.publication_run_id = publicationRun.id;
        body.document_ids = null;
        body.workflow = "library";
      }
      let finishedResearch;
      if (mode === "Research") {
        const created = await api("/research-runs", {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
        });
        if (version === selectionVersion.current) rememberRun(created);
        finishedResearch = await api(`/research-runs/${created.id}/resume`, { method: "POST" });
        if (version === selectionVersion.current) rememberRun(finishedResearch);
      } else await api("/query", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }, (event) => receiveReply(version, requestId, event));
      const [saved] = await Promise.all([api(`/chats/${targetId}`), refreshThreads()]);
      await showSavedMessages(saved, version, finishedResearch);
    } catch (failure) {
      if (version === selectionVersion.current) {
        setError(failure.message);
        if (targetId) {
          try {
            const saved = await api(`/chats/${targetId}`);
            if (version === selectionVersion.current) setMessages(saved.messages);
          } catch { /* Preserve the error if the server is temporarily unavailable. */ }
        }
      }
    } finally {
      if (version === selectionVersion.current) {
        setStreamingReply(null);
        setSendingMode(null);
      }
    }
  }

  /** Resume only on explicit user action; the server owns the saved graph state. */
  async function resumeResearch(run = researchRun) {
    if (!run || sending) return;
    const version = selectionVersion.current;
    setActiveResearchId(run.id);
    setSendingMode("Research");
    setError("");
    try {
      const finished = await api(`/research-runs/${run.id}/resume`, { method: "POST" });
      if (version === selectionVersion.current) rememberRun(finished);
      const saved = await api(`/chats/${finished.chat_id}`);
      await showSavedMessages(saved, version, finished);
    } catch (failure) {
      if (version === selectionVersion.current) setError(failure.message);
    } finally {
      if (version === selectionVersion.current) {
        setStreamingReply(null);
        setSendingMode(null);
      }
    }
  }

  /** Request cancellation while a provider call may still be finishing. */
  async function cancelResearch(run = researchRun) {
    if (!run) return;
    const version = selectionVersion.current;
    try {
      const updated = await api(`/research-runs/${run.id}/cancel`, { method: "POST" });
      if (version === selectionVersion.current) rememberRun(updated);
    } catch (failure) {
      if (version === selectionVersion.current) setError(failure.message);
    }
  }

  async function approvePapers(run, ids) {
    const version = selectionVersion.current;
    setError("");
    const updated = await api(`/research-runs/${run.id}/approve`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ selected_ids: ids, include_metadata: true }),
    });
    if (version === selectionVersion.current) {
      paperVersion.current += 1;
      rememberRun(updated);
      closePublication(run.id);
      setPublicationRunId(run.id);
      setUsePublications(true);
      if (updated.papers.some((paper) => paper.selected)) {
        setChatMode("Research");
      }
    }
  }

  function openPublication(run, event) {
    reviewTrigger.current = { id: run.id, element: event.currentTarget };
    setReviewId(run.id);
    requestAnimationFrame(() => document.getElementById("publication-results-title")?.focus());
  }

  function closePublication(id) {
    setReviewId((current) => current === id ? null : current);
    const trigger = reviewTrigger.current;
    if (trigger?.id === id) {
      requestAnimationFrame(() => {
        if (trigger.element.isConnected) trigger.element.focus({ preventScroll: true });
      });
    }
  }

  async function setPaperBookmark(run, paper) {
    const version = selectionVersion.current;
    if (paper.bookmark_id) {
      await api(`/paper-library/bookmarks/${paper.bookmark_id}`, { method: "DELETE" });
      if (version === selectionVersion.current) clearBookmark(paper.bookmark_id);
    } else {
      await api(`/research-runs/${run.id}/papers/${paper.id}/bookmark`, { method: "PUT" });
    }
    const source = await api(`/research-runs/${run.id}`);
    if (version === selectionVersion.current) {
      paperVersion.current += 1;
      setResearchRuns((current) => updateRun(current, source));
    }
  }

  function clearBookmark(id) {
    paperVersion.current += 1;
    setResearchRuns((current) => current.map((run) => ({
      ...run, papers: run.papers.map((paper) => paper.bookmark_id === id ? { ...paper, bookmark_id: null } : paper),
    })));
  }

  function rememberLibraryBookmark(paper, bookmarkId) {
    if (!paper.arxiv_id) return;
    paperVersion.current += 1;
    setResearchRuns((current) => current.map((run) => ({
      ...run, papers: run.papers.map((candidate) => candidate.arxiv_id === paper.arxiv_id ? { ...candidate, bookmark_id: bookmarkId } : candidate),
    })));
  }

  async function retryPaper(run, id) {
    const version = selectionVersion.current;
    await api(`/publication-imports/${id}/retry`, { method: "POST" });
    const source = await api(`/research-runs/${run.id}`);
    if (version === selectionVersion.current) {
      paperVersion.current += 1;
      setResearchRuns((current) => updateRun(current, source));
    }
  }

  async function dismissPaper(run, paper) {
    const version = selectionVersion.current;
    const { dismissed_ids } = await api(`/research-runs/${run.id}/papers/${paper.id}/dismissal`, { method: "POST" });
    if (version !== selectionVersion.current) return;
    paperVersion.current += 1;
    setResearchRuns((current) => current.map((item) => item.id === run.id ? { ...item, dismissed_ids } : item));
  }

  async function updateThread(id, changes) {
    const updated = await api(`/chats/${id}`, {
      method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes),
    });
    threadListVersion.current += 1;
    setRecentThreads((current) => current.map((thread) => thread.id === id ? updated : thread)
      .sort((left, right) => Date.parse(right.updated_at) - Date.parse(left.updated_at)));
    refreshThreads().catch(() => {});
  }

  function handleThreadAction(action, thread) {
    if (action === "share") return openShare();
    if (action === "star") return updateThread(thread.id, { starred: !thread.starred });
    setThreadAction({ action, thread });
  }

  async function confirmThreadAction(action, id, title) {
    if (action === "rename") return updateThread(id, { title });
    const version = selectionVersion.current;
    await api(`/chats/${id}`, { method: "DELETE" });
    threadListVersion.current += 1;
    setRecentThreads((current) => current.filter((thread) => thread.id !== id));
    refreshThreads().catch(() => {});
    if (chatId === id && version === selectionVersion.current) newChat();
  }

  return (
    <div className={`app-shell openpaper-workspace ${sidebarCollapsed ? "openpaper-sidebar-collapsed" : ""}`}>
      {mobileSidebarOpen && <button className="sidebar-scrim" aria-label="Close menu" onClick={() => setMobileSidebarOpen(false)} />}
      <aside className={`sidebar ${mobileSidebarOpen ? "mobile-open" : ""}`}>
        <div className="sidebar-topline">
          <button className="brand-button" type="button" onClick={newChat} aria-label="OpenPaper home">
            <OpenPaperMark size={24} />
            <span className="brand-name">OpenPaper</span>
          </button>
          <button
            className="workspace-sidebar-toggle"
            type="button"
            aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            aria-expanded={!sidebarCollapsed}
            aria-controls="workspace-sidebar-panel"
            onClick={() => setSidebarCollapsed((value) => !value)}
          >
            <Icon name="panel" size={17} />
          </button>
          <button className="workspace-sidebar-close" type="button" aria-label="Close navigation" onClick={() => setMobileSidebarOpen(false)}>
            <Icon name="x" size={19} />
          </button>
        </div>

        <div className="workspace-sidebar-panel" id="workspace-sidebar-panel">
          <nav className="sidebar-nav" aria-label="Main navigation">
            <button className="new-chat-button" aria-label="New chat" title="New chat (Ctrl+Shift+O)" aria-keyshortcuts="Control+Shift+O Meta+Shift+O" onClick={newChat}>
              <Icon name="plus" />
              <span>New chat</span>
              <kbd className="sidebar-shortcut" aria-hidden="true">Ctrl + Shift + O</kbd>
            </button>
            <button className="sidebar-nav-item search-star-trigger" type="button" aria-label="Search" title="Search (Ctrl+K)" aria-keyshortcuts="Control+K Meta+K" aria-haspopup="dialog" onClick={openHistory}>
              <span>Search</span>
              <kbd className="sidebar-shortcut" aria-hidden="true">Ctrl + K</kbd>
            </button>
            <button className={`sidebar-nav-item ${page !== "chat" ? "active" : ""}`} aria-label="Library" title="Library" onClick={() => navigate("kb")} aria-current={page !== "chat" ? "page" : undefined}>
              <Icon name="library" size={18} />
              <span>Library</span>
            </button>
            <SidebarMore onOpenTrash={() => setTrashOpen(true)} />
            <details className="sidebar-recents">
              <summary className="sidebar-nav-item">
                <span>Recents</span>
                <Icon className="sidebar-recents-chevron" name="chevronDown" size={15} />
              </summary>
              {recentThreads.length > 0 ? (
                <ul className="sidebar-recent-list" aria-label="Latest chats">
                  {recentThreads.slice(0, 5).map((thread) => (
                    <li className="chat-list-row" key={thread.id}>
                      <button
                        className="sidebar-recent-chat"
                        type="button"
                        title={thread.title}
                        aria-current={page === "chat" && chatId === thread.id ? "true" : undefined}
                        onClick={() => openChat(thread.id)}
                      >
                        {thread.starred && <span className="chat-sr-only">Starred: </span>}
                        <span className="chat-thread-title">{thread.title}</span>
                        {thread.starred && <Icon className="chat-thread-star" name="starFilled" size={13} />}
                      </button>
                      <ChatThreadActions thread={thread} onAction={handleThreadAction} />
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="sidebar-recents-status" role="status">{historyStatus === "loading" ? "Loading chats…" : historyStatus === "error" ? "Could not load chat history." : "No chats yet."}</p>
              )}
            </details>
          </nav>

          <div className="sidebar-bottom">
            <div className="account-row">
              <UserButton />
              <span className="account-copy"><strong>{user?.fullName || user?.primaryEmailAddress?.emailAddress || "Your account"}</strong></span>
              <button className="account-settings" type="button" aria-label="Account settings" title="Account settings" onClick={openSettings}><Icon name="settings" size={17} /></button>
            </div>
          </div>
        </div>
      </aside>

      <main className="workspace">
        {error && <div className="inline-error" role="alert">{error}</div>}
        {page === "chat" && <div className="discovery-workspace">
          <Chat
            key={chatView}
            initialPaper={initialPaper}
            messages={messages} streamingReply={streamingReply} canShare={Boolean(chatId)} openingChat={loadingChat}
            loading={sending || loadingChat || Boolean(researchRun && ["queued", "running"].includes(researchRun.status))}
            onSend={sendQuestion} researchEnabled={researchEnabled} discoveryEnabled={features.discovery_enabled}
            mode={chatMode} onModeChange={setChatMode}
            researchRuns={researchRuns} researchStarting={sendingMode === "Research" && !researchRun}
            researchExecuting={sending} quickAnswerLoading={sendingMode === "Quick answer"}
            onResumeResearch={resumeResearch} onCancelResearch={cancelResearch}
            openPublication={(run) => hasPublicationResults(run) ? (event) => openPublication(run, event) : undefined}
            openPublicationId={reviewId}
            publicationScoped={Boolean(usePublications && publicationRun?.papers.some((paper) => paper.selected))}
            renderPublication={(run) => hasPublicationResults(run) && <PublicationSummary key={run.id} run={run}
              active={reviewId === run.id} onOpen={(event) => openPublication(run, event)}
              showTrigger={!Number.isInteger(run.ranked_paper_count) || !run.actions?.some((action) => action.search_activity?.length)}
              usingSelection={usePublications && publicationRunId === run.id} onUseSelection={(checked) => {
                setPublicationRunId(run.id); setUsePublications(checked);
              }} onBookmark={(paper) => setPaperBookmark(run, paper)}
              onRetry={(id) => retryPaper(run, id)} importsEnabled={features.imports_enabled} />}
            onMenu={() => setMobileSidebarOpen(true)} onHome={newChat} onHistory={openHistory} onShare={openShare} onOpenLibrary={() => navigate("kb")}
          />
          {reviewRun && <PublicationPanel key={reviewRun.id} run={reviewRun} draft={reviewDrafts[reviewRun.id] ?? []}
            onDraftChange={(ids) => setReviewDrafts((current) => ({ ...current, [reviewRun.id]: ids }))}
            onClose={() => closePublication(reviewRun.id)}
            onApprove={(ids) => approvePapers(reviewRun, ids)} onBookmark={(paper) => setPaperBookmark(reviewRun, paper)}
            onRetry={(id) => retryPaper(reviewRun, id)} onDismiss={(paper) => dismissPaper(reviewRun, paper)}
            importsEnabled={features.imports_enabled}
            importLimit={features.import_limit} researchEnabled={researchEnabled} />}
        </div>}
        {page === "kb" && <KnowledgeBase libraryRevision={libraryRevision} onMenu={() => setMobileSidebarOpen(true)} onBookmark={rememberLibraryBookmark} onUnbookmark={clearBookmark}
          paperUrl={(id) => workspaceUrl("paper", id).href} onViewPaper={(id) => navigate("paper", id)} />}
        {page === "paper" && <LibraryPaperPage key={paperId} paperId={paperId} onBack={() => navigate("kb")}
          onChat={(paper, title) => {
            newChat();
            setInitialPaper({ id: paper.document_id, file_name: title });
          }} />}
      </main>
      <ChatHistory dialogRef={historyRef} threads={recentThreads} status={historyStatus} chatId={chatId} onOpen={openChat} onAction={handleThreadAction} />
      <ChatShareDialog dialogRef={shareRef} />
      {threadAction?.action === "rename" && <ChatChangeDialog thread={threadAction.thread}
        onClose={() => setThreadAction(null)} onConfirm={confirmThreadAction} />}
      {threadAction?.action === "delete" && <DeleteConfirmation title={`Delete “${threadAction.thread.title}”?`}
        description="This chat and its messages will be permanently deleted."
        onClose={() => setThreadAction(null)}
        onConfirm={() => confirmThreadAction("delete", threadAction.thread.id)} />}
      {trashOpen && <PaperTrash onClose={() => setTrashOpen(false)}
        onRestored={() => setLibraryRevision((value) => value + 1)} />}
    </div>
  );
}

function ChatHistory({ dialogRef, threads, status, chatId, onOpen, onAction }) {
  const [query, setQuery] = useState("");
  const filter = query.trim().toLowerCase();
  const matching = threads.filter((thread) => thread.title.toLowerCase().includes(filter));

  return (
    <dialog className="chat-history" ref={dialogRef} aria-label="Search" onClose={() => setQuery("")}>
      <header className="chat-history-header">
        <label className="chat-history-search">
          <Icon name="search" size={18} />
          <input type="search" aria-label="Search chat titles" placeholder="Search" value={query} onChange={(event) => setQuery(event.target.value)} autoFocus />
        </label>
        <button type="button" onClick={() => dialogRef.current.close()} aria-label="Close chat search"><Icon name="x" size={20} /></button>
      </header>
      <h2 className="chat-history-section-title" id="chat-history-results-title">{filter ? "Search results" : "Recents"}</h2>
      <section className="chat-history-results" aria-labelledby="chat-history-results-title">
        {matching.map((thread) => (
          <div className="chat-list-row" key={thread.id}>
            <button className="chat-history-thread" type="button" aria-current={chatId === thread.id ? "true" : undefined} onClick={() => {
              dialogRef.current.close();
              onOpen(thread.id);
            }}>
              <Icon className={thread.starred ? "chat-thread-star" : ""} name={thread.starred ? "starFilled" : "message"} />
              <span className="chat-thread-title">{thread.starred && <span className="chat-sr-only">Starred: </span>}{thread.title}</span>
              {thread.updated_at && <ChatHistoryDate timestamp={thread.updated_at} />}
            </button>
            <ChatThreadActions thread={thread} onAction={onAction} />
          </div>
        ))}
        {matching.length === 0 && <p role="status">{status === "loading" ? "Loading chats…" : status === "error" ? "Could not load chat history." : filter ? "No matching chats." : "No chats yet."}</p>}
      </section>
    </dialog>
  );
}

function ChatHistoryDate({ timestamp }) {
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) return null;
  const daysAgo = localCalendarDay(new Date()) - localCalendarDay(date);
  const fullDate = historyDate.format(date);
  const label = daysAgo === 0 ? "Today" : daysAgo === 1 ? "Yesterday" : daysAgo > 1 && daysAgo < 7 ? `${daysAgo}d` : fullDate;

  return <time dateTime={timestamp} title={fullDate}>{label}</time>;
}
