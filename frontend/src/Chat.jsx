import { Fragment, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";
import binoculars from "./assets/binoculars.svg";
import { formatAnswerMarkdown } from "./answerMarkdown";
import Icon, { OpenPaperMark } from "./Icons";
import LandingHeading from "./LandingHeading";
import { pendingPaperStatuses } from "./paperStatus";
import ResearchActivity from "./ResearchActivity";
import { uploadPaper } from "./uploadPaper";
import useApi from "./useApi";

const promptSuggestions = [
  { label: "Compare paper methods", prompt: "Compare the methods and key findings across these papers." },
  { label: "Summarize key findings", prompt: "Summarize the main findings and explain the evidence for each." },
  { label: "Find limitations and future work", prompt: "What limitations do these papers report, and what future work do they suggest?" },
  { label: "Discover related papers", prompt: "Find papers related to ", discovery: true },
];

export default function Chat({ messages, streamingReply, canShare, loading, onSend, researchEnabled, discoveryEnabled, mode, onModeChange, researchRuns = [], researchStarting, researchExecuting, quickAnswerLoading, onResumeResearch, onCancelResearch, renderPublication, publicationScoped, onMenu, onHome, onHistory, onShare, onOpenLibrary }) {
  const api = useApi();
  const [input, setInput] = useState("");
  const [selectedPaper, setSelectedPaper] = useState(null);
  const [findPapers, setFindPapers] = useState(false);
  const canDiscover = researchEnabled && Boolean(discoveryEnabled);
  const findingPapers = mode === "Research" && canDiscover && findPapers;
  const [papers, setPapers] = useState([]);
  const [loadingPapers, setLoadingPapers] = useState(false);
  const [papersError, setPapersError] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadFeedback, setUploadFeedback] = useState(null);
  const [openMenu, setOpenMenu] = useState(null);
  const dropdownRef = useRef(null);
  const actionsRef = useRef(null);
  const textareaRef = useRef(null);
  const messagesEndRef = useRef(null);
  const scrollRef = useRef(null);
  const followActivity = useRef(true);
  const liveReply = streamingReply && !messages.some((message) =>
    message.role === "assistant" && message.request_id === streamingReply.request_id) ? streamingReply : null;

  useEffect(() => {
    function closeDropdowns(event) {
      if (!dropdownRef.current?.contains(event.target) && !actionsRef.current?.contains(event.target)) setOpenMenu(null);
    }
    document.addEventListener("mousedown", closeDropdowns);
    return () => document.removeEventListener("mousedown", closeDropdowns);
  }, []);

  useEffect(() => {
    followActivity.current = true;
    messagesEndRef.current?.scrollIntoView({ block: "end" });
  }, [messages, loading]);

  useEffect(() => {
    if (followActivity.current) messagesEndRef.current?.scrollIntoView({ block: "end" });
  }, [researchRuns, researchStarting, liveReply]);

  async function openPapers() {
    if (openMenu === "attach") {
      setOpenMenu(null);
      return;
    }
    setOpenMenu("attach");
    if (loadingPapers || publicationScoped) return;
    setLoadingPapers(true);
    setPapersError(false);
    try {
      const data = await api("/documents");
      setPapers((data.documents || []).filter((paper) => paper.status === "ready"));
    } catch {
      setPapersError(true);
    } finally {
      setLoadingPapers(false);
    }
  }

  async function sendMessage(prompt = input) {
    const question = prompt.trim();
    if (!question || loading) return;
    setOpenMenu(null);
    setInput("");
    setFindPapers(false);
    await onSend(question, selectedPaper ? [selectedPaper.id] : null, researchEnabled ? mode : "Quick answer", findingPapers);
  }

  async function uploadFromChat(file) {
    setUploading(true);
    setUploadFeedback({ text: `Uploading ${file.name}…` });
    try {
      const result = await uploadPaper(api, file);
      if (result.status === "failed") {
        setUploadFeedback({ text: result.message, error: true });
      } else {
        const state = pendingPaperStatuses.has(result.status) ? "is queued in" : "is already in";
        setUploadFeedback({ text: `${file.name} ${state} the Library.` });
      }
    } catch (failure) {
      setUploadFeedback({ text: failure.message, error: true });
    } finally {
      setUploading(false);
    }
  }

  function handleKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      sendMessage();
    }
  }

  function setPaperSearch(enabled) {
    if (enabled) onModeChange("Research");
    setFindPapers(enabled);
  }

  function draftQuestion({ prompt, discovery = false }) {
    setPaperSearch(discovery);
    setInput(prompt);
    setOpenMenu(null);
    textareaRef.current?.focus();
  }

  const paperOptions = { papers, loadingPapers, papersError, selectedPaper };
  const runsByRequest = new Map(researchRuns.map((run) => [run.request_id, run]));
  const visibleRequests = new Set(messages.filter((message) => message.role === "user").map((message) => message.request_id));
  const orphanedRuns = researchRuns.filter((run) => !visibleRequests.has(run.request_id) && ["waiting_papers", "queued", "running"].includes(run.status));
  const activityProps = { executing: researchExecuting, onResume: onResumeResearch, onCancel: onCancelResearch, enabled: researchEnabled };
  const composerProps = {
    input, setInput, handleKeyDown, sendMessage, loading, selectedPaper, setSelectedPaper,
    dropdownRef, textareaRef, mode, setMode: onModeChange,
    openMenu, setOpenMenu, researchEnabled, canDiscover, publicationScoped, findingPapers, setPaperSearch,
    onUpload: uploadFromChat, uploading,
  };

  const chatActions = (
    <div className="chat-actions" ref={actionsRef} onKeyDown={(event) => {
      if (event.key === "Escape" && openMenu === "attach") {
        actionsRef.current.querySelector('[aria-expanded="true"]')?.focus();
        setOpenMenu(null);
      }
    }}>
      <div className="chat-action-menu">
        <button type="button" aria-expanded={openMenu === "attach"} onClick={openPapers}><Icon name="paperclip" />Attach papers</button>
        {openMenu === "attach" && <div className="floating-menu chat-action-options">
          {publicationScoped ? <span>Using the approved paper selection.</span> : <PaperOptions {...paperOptions} onSelect={(paper) => {
            setFindPapers(false);
            setSelectedPaper(paper);
            setOpenMenu(null);
            textareaRef.current?.focus();
          }} />}
          <button type="button" onClick={onOpenLibrary}>Upload PDF in the Library</button>
        </div>}
      </div>
    </div>
  );

  return (
    <div className={`chat-page ${messages.length ? "has-messages" : ""}`}>
      <WorkspaceHeader canShare={canShare} onMenu={onMenu} onHome={onHome} onHistory={onHistory} onShare={onShare} />
      {messages.length === 0 && !orphanedRuns.length ? (
        <section className="chat-empty-state">
          <div className="empty-content">
            <div className="chat-mascot"><OpenPaperMark size={64} /></div>
            <LandingHeading />
            <Composer {...composerProps} />
            <UploadFeedback feedback={uploadFeedback} />
            {chatActions}
            <div className="chat-suggestions" role="group" aria-label="Suggested prompts">
              {promptSuggestions.map((suggestion) => {
                const unavailable = suggestion.discovery && !canDiscover;
                return <button type="button" key={suggestion.label} disabled={unavailable}
                  title={unavailable ? "Paper discovery is unavailable on this server" : undefined} onClick={() => draftQuestion(suggestion)}>
                  <Icon name="arrowTurnRight" size={18} />{suggestion.label}
                </button>;
              })}
            </div>
          </div>
          <p className="chat-disclaimer">OpenPaper can make mistakes. Verify important claims in the cited pages.</p>
        </section>
      ) : (
        <section className="conversation-layout">
          <div className="conversation-scroll" ref={scrollRef} onScroll={() => {
            const viewport = scrollRef.current;
            followActivity.current = viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 100;
          }}>
            <div className="conversation">
              {messages.map((message, index) => {
                const run = message.role === "user" && runsByRequest.get(message.request_id);
                return <Fragment key={message.request_id ? `${message.role}-${message.request_id}` : message.id ?? index}>
                  <ChatMessage message={message} />
                  {run && <ResearchActivity key={run.id} run={run} {...activityProps} />}
                  {run && renderPublication(run)}
                </Fragment>;
              })}
              {orphanedRuns.map((run) => <ResearchActivity key={run.id} run={run} {...activityProps} />)}
              {researchStarting && <ResearchActivity {...activityProps} />}
              {liveReply && <ChatMessage message={liveReply} streaming />}
              {quickAnswerLoading && !streamingReply && <div className="message assistant" role="status"><span className="chat-sr-only">Preparing answer</span><div className="ai-thinking-lines" aria-hidden="true"><span /><span /><span /></div></div>}
              <div ref={messagesEndRef} />
            </div>
          </div>
          <div className="conversation-composer-wrap">
            <Composer compact {...composerProps} />
            <UploadFeedback feedback={uploadFeedback} />
            {chatActions}
            <p className="chat-disclaimer">OpenPaper can make mistakes. Verify important claims in the cited pages.</p>
          </div>
        </section>
      )}
    </div>
  );
}

const messageClock = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });
const messageDate = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

function ChatMessage({ message, streaming = false }) {
  const [copyState, setCopyState] = useState("");
  const copyTimer = useRef(null);
  const user = message.role === "user";
  const markdown = user ? message.text : formatAnswerMarkdown(message.text);
  const date = message.created_at ? new Date(message.created_at) : null;
  const timestamp = date && !Number.isNaN(date.getTime()) &&
    <time className="message-time" dateTime={date.toISOString()} title={messageDate.format(date)}>{messageClock.format(date)}</time>;

  useEffect(() => () => clearTimeout(copyTimer.current), []);

  async function copyAnswer() {
    clearTimeout(copyTimer.current);
    try {
      await navigator.clipboard.writeText(markdown);
      setCopyState("Copied");
    } catch {
      setCopyState("Copy failed");
    }
    copyTimer.current = setTimeout(() => setCopyState(""), 2500);
  }

  return (
    <article className={`message ${message.role} ${message.error ? "message-error" : ""}`}
      aria-label={user ? "Your message" : "OpenPaper response"} tabIndex={user && timestamp ? 0 : undefined}>
      <div className="message-body">
        <div className="message-content"><ReactMarkdown remarkPlugins={[remarkMath]} rehypePlugins={[rehypeKatex]}>{markdown}</ReactMarkdown></div>
        {message.sources?.length > 0 && (
          <div className="message-sources">
            <span className="source-heading">Sources</span>
            <div className="source-list">
              {message.sources.slice(0, 4).map((source, index) => (
                <div className="source-chip" key={`${source.paper}-${index}`} title={source.paper}>
                  <span>{index + 1}</span><strong>{source.paper}</strong><small>{source.page_start ? `p. ${source.page_start}` : `chunk ${source.chunk_index}`}</small>
                </div>
              ))}
            </div>
          </div>
        )}
        {user ? timestamp : !streaming && <div className="message-actions">
          <button type="button" onClick={copyAnswer} aria-label="Copy response" title="Copy response">
            <Icon name={copyState === "Copied" ? "check" : "copy"} size={16} />
          </button>
          {timestamp}
          <span className="message-copy-feedback" role="status">{copyState}</span>
        </div>}
      </div>
    </article>
  );
}

function WorkspaceHeader({ canShare, onMenu, onHome, onHistory, onShare }) {
  const mcpNotice = useRef(null);
  const [showMcpStatus, setShowMcpStatus] = useState(false);

  useEffect(() => {
    if (!showMcpStatus) return;
    const timer = setTimeout(() => setShowMcpStatus(false), 3000);
    function dismissOnOutsideClick(event) {
      if (!mcpNotice.current?.contains(event.target)) setShowMcpStatus(false);
    }
    document.addEventListener("click", dismissOnOutsideClick, true);
    return () => {
      clearTimeout(timer);
      document.removeEventListener("click", dismissOnOutsideClick, true);
    };
  }, [showMcpStatus]);

  return (
    <header className="workspace-header chat-header">
      <div className="chat-header-start">
        <button className="mobile-menu-button" type="button" onClick={onMenu} aria-label="Open navigation"><Icon name="menu" /></button>
        <button className="chat-mobile-brand" type="button" onClick={onHome} aria-label="OpenPaper home"><OpenPaperMark size={21} />OpenPaper</button>
      </div>
      <div className="chat-mcp" ref={mcpNotice}>
        <button className="chat-mcp-trigger" type="button" aria-controls="chat-mcp-status" aria-expanded={showMcpStatus} onClick={() => setShowMcpStatus((visible) => !visible)}>Connect MCP</button>
        <p className="chat-mcp-status" id="chat-mcp-status" role="status">{showMcpStatus ? "On the Way" : ""}</p>
      </div>
      <div className="chat-header-actions">
        <button className="chat-history-trigger" type="button" onClick={onHistory} aria-label="History" aria-haspopup="dialog"><Icon name="history" size={22} /><span>History</span></button>
        {canShare && <button className="chat-share-trigger" type="button" aria-label="Share chat" title="Share chat" aria-haspopup="dialog" onClick={onShare}><Icon name="share" size={18} /></button>}
        <a className="chat-repo-link" href="https://github.com/Muhdhammad/openpaper" target="_blank" rel="noreferrer" aria-label="OpenPaper GitHub repository" title="View OpenPaper on GitHub" />
      </div>
    </header>
  );
}

function Composer({ compact = false, input, setInput, handleKeyDown, sendMessage, loading, selectedPaper, setSelectedPaper, dropdownRef, textareaRef, mode, setMode, openMenu, setOpenMenu, researchEnabled, canDiscover, publicationScoped, findingPapers, setPaperSearch, onUpload, uploading }) {
  const fileInputRef = useRef(null);
  const promptLabel = findingPapers ? "Describe the papers you want to find…" : compact ? "Ask a follow-up…" : "Ask about your papers…";
  const modeLabel = mode === "Research" ? "Research mode" : mode;
  const modes = [
    { value: "Quick answer", label: "Quick answer", description: "Get a direct answer from your papers." },
    { value: "Research", label: "Research mode", description: "Review sources in steps and check for missing evidence.", disabled: !researchEnabled },
  ];

  function closeMenu() {
    dropdownRef.current.querySelector('[aria-expanded="true"]')?.focus();
    setOpenMenu(null);
  }

  return (
    <div className={`composer${compact ? " compact" : ""}`}>
      <textarea ref={textareaRef} rows={compact ? 1 : 2} value={input} aria-label={findingPapers ? "Paper search" : "Question"} placeholder={promptLabel} onChange={(event) => setInput(event.target.value)} onKeyDown={handleKeyDown} />
      <div className="composer-footer">
        <div className="composer-menus" ref={dropdownRef} onKeyDown={(event) => {
          if (event.key === "Escape" && openMenu) closeMenu();
        }}>
          <button className="composer-upload" type="button" disabled={uploading} aria-label="Upload PDF"
            title="Upload PDF" onClick={() => { setOpenMenu(null); fileInputRef.current?.click(); }}>
            <Icon name="plus" size={19} />
          </button>
          <input ref={fileInputRef} type="file" accept="application/pdf,.pdf" hidden onChange={(event) => {
            const file = event.target.files?.[0];
            event.target.value = "";
            if (file) onUpload(file);
          }} />
          <div className="composer-menu composer-mode">
            <button type="button" className={mode === "Research" ? "active" : ""} aria-expanded={openMenu === "mode"} aria-label={`Answer mode: ${modeLabel}`} onClick={() => setOpenMenu(openMenu === "mode" ? null : "mode")}>
              {mode === "Research" ? <img className="composer-research-icon" src={binoculars} width="19" height="15" alt="" /> : <Icon name="compass" size={15} />}
              {modeLabel}<Icon name="chevronDown" size={13} />
            </button>
            {openMenu === "mode" && <div className="floating-menu mode-menu">{modes.map(({ value, label, description, disabled }) => (
              <button type="button" key={value} aria-label={label} aria-pressed={mode === value} disabled={disabled} onClick={() => {
                setMode(value);
                setPaperSearch(false);
                closeMenu();
              }}>
                <strong>{label}</strong>
                <span>{disabled ? "Unavailable on this server. " : ""}{description}</span>
              </button>
            ))}</div>}
          </div>
          <div className="composer-menu composer-find-papers">
            <button className="search-star-trigger" type="button" disabled={!canDiscover} aria-pressed={findingPapers}
              title={!canDiscover ? "Paper discovery is unavailable on this server" : undefined} onClick={() => {
                setPaperSearch(!findingPapers);
                setOpenMenu(null);
                textareaRef.current?.focus();
              }}>Find papers</button>
          </div>
          {!findingPapers && publicationScoped && <span className="composer-scope"><Icon name="layers" size={15} />Approved selection</span>}
          {!findingPapers && !publicationScoped && selectedPaper && (
            <div className="composer-attachment" title={selectedPaper.file_name}>
              <Icon name="file" size={14} /><span>{selectedPaper.file_name}</span>
              <button type="button" aria-label="Remove attached paper" onClick={() => {
                setSelectedPaper(null);
                textareaRef.current?.focus();
              }}><Icon name="x" size={14} /></button>
            </div>
          )}
        </div>
        <button className="send-button" type="button" disabled={!input.trim() || loading} onClick={() => sendMessage()} aria-label={findingPapers ? "Search for papers" : "Send message"}><Icon name="arrowUp" size={20} /></button>
      </div>
    </div>
  );
}

function UploadFeedback({ feedback }) {
  return <p className={`composer-upload-feedback${feedback?.error ? " is-error" : ""}`} role="status">{feedback?.text}</p>;
}

function PaperOptions({ papers, loadingPapers, papersError, selectedPaper, onSelect }) {
  return <>
    {selectedPaper && <button type="button" onClick={() => onSelect(null)}>Clear attachment</button>}
    {loadingPapers && <span role="status">Loading library…</span>}
    {papersError && <span role="status">Could not load the paper library.</span>}
    {!loadingPapers && !papersError && papers.length === 0 && <span>No ready papers in the library.</span>}
    {!loadingPapers && !papersError && papers.map((paper) => <button type="button" key={paper.id} aria-pressed={selectedPaper?.id === paper.id} onClick={() => onSelect(paper)}>{paper.file_name}</button>)}
  </>;
}
