const API = {
    getDocuments: () => fetch('/api/documents').then(r => r.json()),
    uploadDocument: (file) => fetch('/api/documents/upload', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/octet-stream',
            'X-Filename': encodeURIComponent(file.name),
        },
        body: file,
    }).then(async r => {
        const data = await r.json();
        if (!r.ok) {
            throw new Error(data.detail || 'Upload failed.');
        }
        return data;
    }),
    getUploadStatus: (jobId) => fetch(`/api/documents/upload/${jobId}`).then(async r => {
        const data = await r.json();
        if (!r.ok) {
            throw new Error(data.detail || 'Could not read upload status.');
        }
        return data;
    }),
    deleteDocument: (name) => fetch(`/api/documents/${encodeURIComponent(name)}`, { method: 'DELETE' }).then(parseApiResponse),
    reindexDocument: (name) => fetch(`/api/documents/${encodeURIComponent(name)}/reindex`, { method: 'POST' }).then(parseApiResponse),
    getConversations: () => fetch('/api/conversations').then(r => r.json()),
    createConversation: () => fetch('/api/conversations', { method: 'POST' }).then(r => r.json()),
    getConversation: (id) => fetch(`/api/conversations/${id}`).then(r => r.json()),
    deleteConversation: (id) => fetch(`/api/conversations/${id}`, { method: 'DELETE' }).then(r => r.json()),
    sendMessage: (data) => fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data),
    }).then(async r => {
        const data = await r.json();
        if (!r.ok) {
            throw new Error(data.detail || 'Something went wrong. Please try again.');
        }
        return data;
    }),
};

async function parseApiResponse(response) {
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Request failed.');
    return data;
}

/* ---------- State ---------- */
let state = {
    currentConversationId: null,
    allDocuments: [],
    selectedDocuments: [],
    conversations: [],
    isWaiting: false,
};

/* ---------- DOM References ---------- */
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const els = {
    sidebar: $('#sidebar'),
    sidebarToggle: $('#sidebar-toggle'),
    mobileMenuBtn: $('#mobile-menu-btn'),
    newChatBtn: $('#new-chat-btn'),
    documentFilters: $('#document-filters'),
    conversationList: $('#conversation-list'),
    chatContainer: $('#chat-container'),
    welcomeScreen: $('#welcome-screen'),
    messagesArea: $('#messages-area'),
    chatInput: $('#chat-input'),
    sendBtn: $('#send-btn'),
    loadingOverlay: $('#loading-overlay'),
    uploadInput: $('#document-upload-input'),
    uploadBtn: $('#document-upload-btn'),
    uploadStatus: $('#upload-status'),
    uploadFileName: $('#upload-file-name'),
    uploadPercent: $('#upload-percent'),
    uploadProgressBar: $('#upload-progress-bar'),
    uploadStageList: $('#upload-stage-list'),
};

const uploadStages = [
    { key: 'queued', label: 'Queued' },
    { key: 'checking', label: 'Checking' },
    { key: 'loading', label: 'Loading' },
    { key: 'chunking', label: 'Chunking' },
    { key: 'embedding', label: 'Embedding' },
    { key: 'stored', label: 'Stored' },
    { key: 'complete', label: 'Ready' },
];

/* ---------- Initialization ---------- */
document.addEventListener('DOMContentLoaded', async () => {
    if (window.matchMedia('(max-width: 768px)').matches) {
        els.sidebar.classList.add('collapsed');
    }
    setupEventListeners();
    await loadInitialData();
});

async function loadInitialData() {
    try {
        const [docData, convData] = await Promise.all([
            API.getDocuments(),
            API.getConversations(),
        ]);

        state.allDocuments = docData.documents || [];
        state.selectedDocuments = [...state.allDocuments];
        state.conversations = convData.conversations || [];

        renderDocumentFilters();
        renderConversationList();
    } catch (err) {
        console.error('Failed to load initial data:', err);
    }
}

/* ---------- Event Listeners ---------- */
function setupEventListeners() {
    els.sidebarToggle.addEventListener('click', toggleSidebar);
    els.mobileMenuBtn.addEventListener('click', toggleSidebar);

    els.newChatBtn.addEventListener('click', startNewChat);

    els.uploadBtn.addEventListener('click', () => els.uploadInput.click());
    els.uploadInput.addEventListener('change', uploadSelectedDocument);

    els.sendBtn.addEventListener('click', sendMessage);
    els.chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    els.chatInput.addEventListener('input', () => {
        els.chatInput.style.height = 'auto';
        els.chatInput.style.height = Math.min(els.chatInput.scrollHeight, 200) + 'px';
        els.sendBtn.disabled = !els.chatInput.value.trim();
    });

    $$('.chip').forEach(chip => {
        chip.addEventListener('click', () => {
            const query = chip.dataset.query;
            els.chatInput.value = query;
            els.sendBtn.disabled = false;
            sendMessage();
        });
    });
}

function toggleSidebar() {
    els.sidebar.classList.toggle('collapsed');
}

/* ---------- Document Filters ---------- */
function renderDocumentFilters() {
    if (!state.allDocuments.length) {
        els.documentFilters.innerHTML = '<p style="padding: 8px 10px; font-size: 0.8rem; color: var(--text-muted);">No documents ingested yet.</p>';
        return;
    }

    els.documentFilters.innerHTML = state.allDocuments.map(doc => `
        <div class="doc-filter-item">
            <label class="doc-select-label">
                <input type="checkbox" value="${escapeHtml(doc)}" checked>
                <span class="doc-name" title="${escapeHtml(doc)}">${escapeHtml(doc)}</span>
            </label>
            <button class="doc-action reindex" data-doc="${escapeHtml(doc)}" title="Re-index document" aria-label="Re-index ${escapeHtml(doc)}">↻</button>
            <button class="doc-action delete" data-doc="${escapeHtml(doc)}" title="Delete document" aria-label="Delete ${escapeHtml(doc)}">×</button>
        </div>
    `).join('');

    els.documentFilters.querySelectorAll('input[type="checkbox"]').forEach(cb => {
        cb.addEventListener('change', () => {
            state.selectedDocuments = Array.from(
                els.documentFilters.querySelectorAll('input:checked')
            ).map(el => el.value);
        });
    });
    els.documentFilters.querySelectorAll('.doc-action.reindex').forEach(button => {
        button.addEventListener('click', () => reindexDocument(button.dataset.doc));
    });
    els.documentFilters.querySelectorAll('.doc-action.delete').forEach(button => {
        button.addEventListener('click', () => deleteDocument(button.dataset.doc));
    });
}

async function reindexDocument(name) {
    try {
        els.uploadBtn.disabled = true;
        renderUploadStatus({ document: name, status: 'queued', stage: 'queued', message: 'Preparing to re-index', progress: 0 });
        const job = await API.reindexDocument(name);
        await pollUploadStatus(job.job_id);
    } catch (err) {
        showUploadError(name, err.message);
    } finally {
        els.uploadBtn.disabled = false;
    }
}

async function deleteDocument(name) {
    if (!confirm(`Delete "${name}" and its search index?`)) return;
    try {
        await API.deleteDocument(name);
        state.allDocuments = state.allDocuments.filter(doc => doc !== name);
        state.selectedDocuments = state.selectedDocuments.filter(doc => doc !== name);
        renderDocumentFilters();
        updateDocumentCheckboxes();
    } catch (err) {
        alert(err.message || 'Could not delete document.');
    }
}

/* ---------- Conversation List ---------- */
function renderConversationList() {
    if (!state.conversations.length) {
        els.conversationList.innerHTML = '<p style="padding: 8px 10px; font-size: 0.8rem; color: var(--text-muted);">No conversations yet.</p>';
        return;
    }

    els.conversationList.innerHTML = state.conversations.map(conv => {
        const title = conv.first_question || conv.title || 'New Chat';
        const truncated = title.length > 32 ? title.slice(0, 32) + '…' : title;
        const isActive = conv.id === state.currentConversationId;
        return `
            <div class="conv-item ${isActive ? 'active' : ''}" data-id="${conv.id}" title="${escapeHtml(title)}">
                <svg class="conv-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
                </svg>
                <span class="conv-title">${escapeHtml(truncated)}</span>
                <button class="conv-delete-btn" data-id="${conv.id}" title="Delete chat" aria-label="Delete chat">
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <polyline points="3 6 5 6 21 6"/>
                        <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>
                        <path d="M10 11v6"/>
                        <path d="M14 11v6"/>
                        <path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/>
                    </svg>
                </button>
            </div>
        `;
    }).join('');

    els.conversationList.querySelectorAll('.conv-item').forEach(item => {
        item.addEventListener('click', () => {
            loadConversation(parseInt(item.dataset.id));
        });
    });

    els.conversationList.querySelectorAll('.conv-delete-btn').forEach(btn => {
        btn.addEventListener('click', (event) => {
            event.stopPropagation();
            deleteChat(parseInt(btn.dataset.id));
        });
    });
}

/* ---------- Chat Logic ---------- */
async function startNewChat() {
    try {
        const data = await API.createConversation();
        state.currentConversationId = data.conversation_id;

        els.welcomeScreen.style.display = 'flex';
        els.messagesArea.style.display = 'none';
        els.messagesArea.innerHTML = '';
        els.chatInput.value = '';
        els.sendBtn.disabled = true;

        const convData = await API.getConversations();
        state.conversations = convData.conversations || [];
        renderConversationList();
    } catch (err) {
        console.error('Failed to create new chat:', err);
    }
}

async function loadConversation(convId) {
    try {
        state.currentConversationId = convId;
        const data = await API.getConversation(convId);

        if (data.documents && data.documents.length > 0) {
            state.selectedDocuments = data.documents;
            updateDocumentCheckboxes();
        }

        els.messagesArea.innerHTML = '';
        if (data.history && data.history.length > 0) {
            els.welcomeScreen.style.display = 'none';
            els.messagesArea.style.display = 'flex';
            data.history.forEach(msg => {
                appendMessage(msg.role, msg.content, msg.sources);
            });
            scrollToBottom();
        } else {
            els.welcomeScreen.style.display = 'flex';
            els.messagesArea.style.display = 'none';
        }

        renderConversationList();
    } catch (err) {
        console.error('Failed to load conversation:', err);
    }
}

async function deleteChat(convId) {
    const conversation = state.conversations.find(conv => conv.id === convId);
    const title = conversation?.first_question || conversation?.title || 'this chat';
    if (!confirm(`Delete "${title}"? This cannot be undone.`)) {
        return;
    }

    try {
        await API.deleteConversation(convId);
        state.conversations = state.conversations.filter(conv => conv.id !== convId);

        if (state.currentConversationId === convId) {
            state.currentConversationId = null;
            els.welcomeScreen.style.display = 'flex';
            els.messagesArea.style.display = 'none';
            els.messagesArea.innerHTML = '';
            els.chatInput.value = '';
            els.chatInput.style.height = 'auto';
            els.sendBtn.disabled = true;
        }

        renderConversationList();
    } catch (err) {
        console.error('Failed to delete chat:', err);
    }
}

function updateDocumentCheckboxes() {
    els.documentFilters.querySelectorAll('input[type="checkbox"]').forEach(cb => {
        cb.checked = state.selectedDocuments.includes(cb.value);
    });
}

async function uploadSelectedDocument() {
    const file = els.uploadInput.files?.[0];
    els.uploadInput.value = '';
    if (!file) return;

    const allowed = ['.pdf', '.doc', '.docx', '.txt', '.md'];
    const lowerName = file.name.toLowerCase();
    if (!allowed.some(ext => lowerName.endsWith(ext))) {
        showUploadError(file.name, 'Unsupported file type.');
        return;
    }

    renderUploadStatus({
        document: file.name,
        status: 'queued',
        stage: 'queued',
        message: 'Uploading file',
        progress: 0,
    });

    els.uploadBtn.disabled = true;
    try {
        const upload = await API.uploadDocument(file);
        await pollUploadStatus(upload.job_id);
    } catch (err) {
        showUploadError(file.name, err.message || 'Upload failed.');
    } finally {
        els.uploadBtn.disabled = false;
    }
}

async function pollUploadStatus(jobId) {
    while (true) {
        const status = await API.getUploadStatus(jobId);
        renderUploadStatus(status);

        if (status.status === 'complete') {
            await refreshDocumentsAfterUpload(status.document);
            await wait(1200);
            resetUploadStatus();
            return;
        }
        if (status.status === 'error') {
            throw new Error(status.message || 'Document ingestion failed.');
        }
        await wait(900);
    }
}

function resetUploadStatus() {
    els.uploadStatus.hidden = true;
    els.uploadStatus.classList.remove('error', 'complete');
    els.uploadFileName.textContent = '';
    els.uploadPercent.textContent = '0%';
    els.uploadProgressBar.style.width = '0%';
    els.uploadStageList.innerHTML = '';
}

async function refreshDocumentsAfterUpload(uploadedDocument) {
    const docData = await API.getDocuments();
    state.allDocuments = docData.documents || [];
    if (uploadedDocument && !state.selectedDocuments.includes(uploadedDocument)) {
        state.selectedDocuments.push(uploadedDocument);
    }
    state.selectedDocuments = state.selectedDocuments.filter(doc => state.allDocuments.includes(doc));
    renderDocumentFilters();
    updateDocumentCheckboxes();
}

function renderUploadStatus(status) {
    const percent = Number.isFinite(status.progress) ? Math.max(0, Math.min(100, status.progress)) : 0;
    els.uploadStatus.hidden = false;
    els.uploadStatus.classList.toggle('error', status.status === 'error');
    els.uploadStatus.classList.toggle('complete', status.status === 'complete');
    els.uploadFileName.textContent = status.document || 'Document';
    els.uploadPercent.textContent = `${percent}%`;
    els.uploadProgressBar.style.width = `${percent}%`;

    const currentIndex = uploadStages.findIndex(stage => stage.key === status.stage);
    const normalizedIndex = currentIndex >= 0 ? currentIndex : 0;
    els.uploadStageList.innerHTML = uploadStages.map((stage, index) => {
        let stateClass = '';
        if (status.status === 'error' && index === normalizedIndex) {
            stateClass = 'error';
        } else if (index < normalizedIndex || status.status === 'complete') {
            stateClass = 'done';
        } else if (index === normalizedIndex) {
            stateClass = 'active';
        }
        const detail = index === normalizedIndex && status.message ? `<span>${escapeHtml(status.message)}</span>` : '';
        return `
            <div class="upload-stage ${stateClass}">
                <span class="upload-stage-dot"></span>
                <div>
                    <strong>${stage.label}</strong>
                    ${detail}
                </div>
            </div>
        `;
    }).join('');
}

function showUploadError(documentName, message) {
    renderUploadStatus({
        document: documentName,
        status: 'error',
        stage: 'queued',
        message,
        progress: 0,
    });
}

function wait(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

async function sendMessage() {
    const query = els.chatInput.value.trim();
    if (!query || state.isWaiting) return;

    if (!state.currentConversationId) {
        const data = await API.createConversation();
        state.currentConversationId = data.conversation_id;
    }

    els.welcomeScreen.style.display = 'none';
    els.messagesArea.style.display = 'flex';

    appendMessage('user', query);
    els.chatInput.value = '';
    els.chatInput.style.height = 'auto';
    els.sendBtn.disabled = true;
    state.isWaiting = true;

    const typingEl = showTypingIndicator();
    scrollToBottom();

    try {
        const response = await API.sendMessage({
            conversation_id: state.currentConversationId,
            query: query,
            selected_documents: state.selectedDocuments,
        });

        typingEl.remove();

        appendMessage('assistant', response.answer, response.sources);
        scrollToBottom();

        const convData = await API.getConversations();
        state.conversations = convData.conversations || [];
        renderConversationList();
    } catch (err) {
        typingEl.remove();
        appendMessage('assistant', err.message || 'Something went wrong. Please try again.');
        console.error('Chat error:', err);
    } finally {
        state.isWaiting = false;
    }
}

/* ---------- Message Rendering ---------- */
function appendMessage(role, content, sources = null) {
    const row = document.createElement('div');
    row.className = `message-row ${role}-message`;

    let formattedContent = formatMarkdown(content);
    const citationIds = new Set((sources || []).map(source => source.citation_id).filter(Boolean));
    formattedContent = formattedContent.replace(/\[(S\d+)\]/g, (match, citationId) => {
        if (!citationIds.has(citationId)) return match;
        return `<button class="inline-citation" type="button" data-citation="${citationId}" aria-label="Open source ${citationId}">[${citationId}]</button>`;
    });

    let sourcesHtml = '';
    if (sources && sources.length > 0) {
        const pills = sources.map(s => {
            const page = s.page ? ` p.${s.page}` : '';
            const excerpt = s.excerpt ? `<span class="source-excerpt">${escapeHtml(s.excerpt)}</span>` : '';
            const citationId = escapeHtml(s.citation_id || 'Source');
            return `<button class="source-pill" type="button" data-citation="${citationId}"><span><strong>${citationId}</strong><span class="source-dot"></span>${escapeHtml(s.source || 'unknown')}${page}</span>${excerpt}</button>`;
        }).join('');
        sourcesHtml = `
            <div class="sources-section">
                <div class="sources-title">Sources</div>
                ${pills}
            </div>
        `;
    }

    row.innerHTML = `
        <div class="message-bubble">
            ${formattedContent}
            ${sourcesHtml}
        </div>
    `;

    els.messagesArea.appendChild(row);

    row.querySelectorAll('.source-pill').forEach(pill => {
        pill.addEventListener('click', () => pill.classList.toggle('expanded'));
    });
    row.querySelectorAll('.inline-citation').forEach(citation => {
        citation.addEventListener('click', () => {
            const pill = row.querySelector(`.source-pill[data-citation="${citation.dataset.citation}"]`);
            if (!pill) return;
            pill.classList.add('expanded');
            pill.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        });
    });

    renderMath(row);
}

function showTypingIndicator() {
    const row = document.createElement('div');
    row.className = 'message-row assistant-message';
    row.innerHTML = `
        <div class="typing-indicator">
            <span class="typing-dot"></span>
            <span class="typing-dot"></span>
            <span class="typing-dot"></span>
        </div>
    `;
    els.messagesArea.appendChild(row);
    return row;
}

function scrollToBottom() {
    els.chatContainer.scrollTo({
        top: els.chatContainer.scrollHeight,
        behavior: 'smooth',
    });
}

/* ---------- Simple Markdown Formatter ---------- */
function formatMarkdown(text) {
    if (!text) return '';

    const mathSegments = [];
    const stashMath = (match) => {
        const token = `@@MATH_${mathSegments.length}@@`;
        mathSegments.push(escapeHtml(match));
        return token;
    };

    let protectedText = text
        .replace(/\$\$[\s\S]+?\$\$/g, stashMath)
        .replace(/\\\[[\s\S]+?\\\]/g, stashMath)
        .replace(/\\\([\s\S]+?\\\)/g, stashMath)
        .replace(/(^|[^\w$])\$([^\n$]+?)\$/g, (match, prefix, formula) => `${prefix}${stashMath(`$${formula}$`)}`);

    let html = escapeHtml(protectedText);

    html = html.replace(/```(\w*)\n([\s\S]*?)```/g, '<pre><code>$2</code></pre>');

    html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

    html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');

    html = html.replace(/(?<!\*)\*([^*]+)\*(?!\*)/g, '<em>$1</em>');

    html = html.replace(/^### (.+)$/gm, '<h3>$1</h3>');
    html = html.replace(/^## (.+)$/gm, '<h2>$1</h2>');
    html = html.replace(/^# (.+)$/gm, '<h1>$1</h1>');

    html = html.replace(/^[\-\*] (.+)$/gm, '<li>$1</li>');
    html = html.replace(/((?:<li>.*<\/li>\n?)+)/g, '<ul>$1</ul>');

    html = html.replace(/^&gt; (.+)$/gm, '<blockquote>$1</blockquote>');

    html = html.replace(/\n\n/g, '</p><p>');
    html = '<p>' + html + '</p>';

    html = html.replace(/<p>\s*<\/p>/g, '');
    html = html.replace(/<p>(<h[1-3]>)/g, '$1');
    html = html.replace(/(<\/h[1-3]>)<\/p>/g, '$1');
    html = html.replace(/<p>(<ul>)/g, '$1');
    html = html.replace(/(<\/ul>)<\/p>/g, '$1');
    html = html.replace(/<p>(<pre>)/g, '$1');
    html = html.replace(/(<\/pre>)<\/p>/g, '$1');
    html = html.replace(/<p>(<blockquote>)/g, '$1');
    html = html.replace(/(<\/blockquote>)<\/p>/g, '$1');

    mathSegments.forEach((math, index) => {
        html = html.replaceAll(`@@MATH_${index}@@`, math);
    });

    return html;
}

function renderMath(container) {
    if (window.MathJax?.typesetPromise) {
        window.MathJax.typesetPromise([container]).catch(err => {
            console.error('MathJax render error:', err);
        });
    }
}

/* ---------- Utilities ---------- */
function escapeHtml(str) {
    if (!str) return '';
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}
