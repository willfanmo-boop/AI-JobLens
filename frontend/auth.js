/* ============================================================================
 * auth.js — 用户注册 / 登录 前端模块(chat.html / jobs.html / resume.html 共用)
 * ----------------------------------------------------------------------------
 * 用法:各页面 <helmet> 中 <script src="./auth.js"></script>,然后在页面的
 * logic class 里:
 *     componentDidMount(){ this.auth = new window.Auth.Controller(this, this.API); this.auth.restore(); }
 *     renderVals(){ return { ...this.auth.renderVals(), ...其它 }; }
 *
 * ============================================================================
 * 【后端接口约定 / BACKEND API CONTRACT】
 * 全部接口以 {apiBase} 为前缀(页面底部 data-props 的 apiBase 字段)。
 * 请求/响应统一 JSON(UTF-8);错误统一 FastAPI 风格:
 *     HTTP 4xx/5xx  ->  { "detail": "错误说明(可直接展示给用户)" }
 *
 * ── 1) 邮箱预检(决定走登录还是注册)────────────────────────────────────────
 * POST {apiBase}/auth/check-email
 *   req : { "email": "a@b.com" }
 *   res : { "exists": true }            // true=已注册,前端进入"输入密码登录"
 *                                       // false=未注册,前端进入"设置密码注册"
 *   说明:若后端暂未实现此接口(404),前端会退化为"先尝试登录,失败再提示注册"。
 *
 * ── 2) 注册 ───────────────────────────────────────────────────────────────
 * POST {apiBase}/auth/register
 *   req : { "email": "a@b.com", "password": "明文密码(>=8位)", "name": "可选,昵称" }
 *   res : AuthResult(见下)
 *   错误:409 邮箱已被注册 / 422 参数不合法
 *
 * ── 3) 登录 ───────────────────────────────────────────────────────────────
 * POST {apiBase}/auth/login          ← 注意:JSON body,不是 OAuth2 form
 *   req : { "email": "a@b.com", "password": "明文密码" }
 *   res : AuthResult
 *   错误:401 邮箱或密码错误
 *
 *   AuthResult = {
 *     "access_token": "JWT 字符串",
 *     "token_type"  : "bearer",
 *     "expires_in"  : 604800,          // 可选,单位秒;前端仅用于本地过期提示
 *     "user": {
 *        "id"        : 1,              // int 或 string(uuid),前端不做运算
 *        "email"     : "a@b.com",
 *        "name"      : "张三",          // 可为 null
 *        "avatar_url": null,           // 可选
 *        "role"      : "user",         // "user" | "admin";只有 admin 能看到 / 使用 "Run Fetch Run now" (#33)
 *        "created_at": "2026-08-28T10:00:00Z"   // ISO8601
 *     }
 *   }
 *
 * ── 4) 取当前用户(刷新页面时用本地 token 续期校验)──────────────────────────
 * GET {apiBase}/auth/me      Header: Authorization: Bearer <access_token>
 *   res : user 对象(同上 AuthResult.user)
 *   错误:401 token 无效/过期 → 前端自动清除本地登录态
 *
 * ── 5) 退出登录 ───────────────────────────────────────────────────────────
 * POST {apiBase}/auth/logout Header: Authorization: Bearer <access_token>
 *   res : { "ok": true }
 *   说明:后端未实现也没关系,前端本地清 token 即可(失败静默)。
 *
 * ── 6) 【预留】第三方 / 邮箱验证码登录(本期不开发,UI 已占位)─────────────────
 * GET  {apiBase}/auth/oauth/{provider}/authorize?redirect_uri=...
 *      provider ∈ google | apple | phone
 *   res : { "authorize_url": "https://..." }  → 前端 window.location = authorize_url
 * GET  {apiBase}/auth/oauth/{provider}/callback?code=...   → 由后端签发 AuthResult
 * POST {apiBase}/auth/email-code/send    req { email }            res { ok, ttl }
 * POST {apiBase}/auth/email-code/verify  req { email, code }      res AuthResult
 *
 * ============================================================================
 * 【业务接口鉴权改造(重要)】
 * 所有业务请求都要带上身份 header,登录态和游客态二选一:
 *     headers: { ...window.Auth.headers() }
 *     登录态 → { Authorization: 'Bearer xxx' }
 *     游客态 → { 'X-Anon-Id': 'uuid...' }        // 未登录也允许使用,见下方【游客模式】
 * 后端据此解析 user_id 或 anon_id,把数据按身份隔离:
 *   • GET/DELETE {apiBase}/chat/sessions   → 只返回/删除当前身份(用户或游客)的会话
 *   • POST       {apiBase}/chat            → 会话归属当前身份
 *   • POST       {apiBase}/resume/upload   → 简历归属当前身份
 *   • GET        {apiBase}/jobs            → 可按用户做推荐/收藏(游客可只看公开列表)
 * 服务端应该要求:每个请求至少带 Authorization 或 X-Anon-Id 之一,两者都没有才算异常(前端逻辑保证一定会带上其一)。
 *
 * ── 【游客模式 / anon_id】──────────────────────────────────────────────────
 * 未登录用户第一次打开页面时,前端会在本地生成一个 anon_id(UUID)并持久化,
 * 之后所有请求都带 `X-Anon-Id: <anon_id>`,让游客的聊天记录/简历能够互相隔离、
 * 刷新页面/关闭重开也不丢(直到清缓存或换设备)。
 *
 * 登录/注册时会带上 X-Anon-Id,后端做 Identity Merge(见 GLOSSARY.md):
 * 游客的聊天记录转到账号下;账号还没有简历时,游客的 Active Resume 也转过去,
 * 账号已有简历则以账号原有的为准,游客的简历被删除。
 * ==========================================================================*/
(function () {
  const STORAGE_KEY = 'joblens.auth.v1';   // localStorage: { access_token, user, saved_at }
  const ANON_KEY = 'joblens.anon_id';      // localStorage: 纯字符串 UUID

  function readSession() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return null;
      const s = JSON.parse(raw);
      return s && s.access_token ? s : null;
    } catch (e) { return null; }
  }
  function writeSession(s) {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(s)); } catch (e) { }
  }
  function clearSession() {
    try { localStorage.removeItem(STORAGE_KEY); } catch (e) { }
  }

  function uuid() {
    if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
    // 兼容没有 crypto.randomUUID 的老浏览器
    return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => {
      const r = (Math.random() * 16) | 0;
      return (c === 'x' ? r : (r & 0x3) | 0x8).toString(16);
    });
  }
  /** 未登录访客的稳定标识:第一次调用时生成并存 localStorage,之后一直复用 */
  function getAnonId() {
    try {
      let id = localStorage.getItem(ANON_KEY);
      if (!id) { id = uuid(); localStorage.setItem(ANON_KEY, id); }
      return id;
    } catch (e) { return uuid(); }   // localStorage 不可用(隐私模式等):每次都是新游客,是可接受的降级
  }

  /** 业务请求用:登录态返回 { Authorization: 'Bearer <token>' },否则返回 { 'X-Anon-Id': ... } */
  function headers() {
    const s = readSession();
    return s ? { Authorization: 'Bearer ' + s.access_token } : { 'X-Anon-Id': getAnonId() };
  }

  async function request(base, path, { method = 'GET', body, auth = false } = {}) {
    const res = await fetch((base || '') + path, {
      method,
      headers: Object.assign(
        body ? { 'Content-Type': 'application/json' } : {},
        auth ? headers() : {}
      ),
      body: body ? JSON.stringify(body) : undefined,
    });
    let data = null;
    try { data = await res.json(); } catch (e) { }
    if (!res.ok) {
      const err = new Error((data && (data.detail || data.message)) || ('HTTP ' + res.status));
      err.status = res.status;
      throw err;
    }
    return data;
  }

  const api = {
    checkEmail: (base, email) => request(base, '/auth/check-email', { method: 'POST', body: { email } }),
    // auth: true -> still logged out here, so this sends X-Anon-Id and the backend merges the
    // visitor's chats and resume into the account (Identity Merge)
    login: (base, email, password) => request(base, '/auth/login', { method: 'POST', body: { email, password }, auth: true }),
    register: (base, email, password, name) => request(base, '/auth/register', { method: 'POST', body: { email, password, name: name || null }, auth: true }),
    me: (base) => request(base, '/auth/me', { auth: true }),
    logout: (base) => request(base, '/auth/logout', { method: 'POST', auth: true }),
  };

  const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

  /* ── UI 控制器:每个页面 new 一个,状态存在控制器内部,变更后 host.forceUpdate() ── */
  class Controller {
    constructor(host, apiBase) {
      this.host = host;
      this.apiBase = (apiBase || '').replace(/\/$/, '');
      this.s = {
        open: false,
        step: 'email',      // 'email' | 'password'
        mode: 'login',      // 'login' | 'register'
        email: '', password: '', password2: '', name: '',
        showPassword: false, showPassword2: false,
        busy: false, error: null,
        user: null,
        menuOpen: false,
      };
    }
    set(patch) { Object.assign(this.s, patch); this.host.forceUpdate(); }

    /** 页面加载时调用:读本地 token,并(可选)向 /auth/me 校验 */
    async restore() {
      const sess = readSession();
      if (!sess) return;
      this.set({ user: sess.user || null });
      try {
        const user = await api.me(this.apiBase);          // BACKEND: GET /auth/me
        writeSession({ ...sess, user });
        this.set({ user });
      } catch (e) {
        if (e.status === 401) { clearSession(); this.set({ user: null }); }
        // 其它错误(后端未启动/未实现 /auth/me)保留本地登录态,不打扰用户
      }
    }

    open() { this.set({ open: true, step: 'email', mode: 'login', password: '', password2: '', name: '', showPassword: false, showPassword2: false, error: null }); }
    close() { this.set({ open: false, busy: false, error: null }); }
    back() { this.set({ step: 'email', password: '', password2: '', showPassword: false, showPassword2: false, error: null }); }
    toggleShowPassword() { this.set({ showPassword: !this.s.showPassword }); }
    toggleShowPassword2() { this.set({ showPassword2: !this.s.showPassword2 }); }

    /** 第一步:邮箱 → 预检,决定登录还是注册 */
    async submitEmail() {
      const email = this.s.email.trim().toLowerCase();
      if (!EMAIL_RE.test(email)) return this.set({ error: 'Please enter a valid email address' });
      this.set({ busy: true, error: null, email });
      try {
        const data = await api.checkEmail(this.apiBase, email);   // BACKEND: POST /auth/check-email
        this.set({ busy: false, step: 'password', mode: data && data.exists ? 'login' : 'register' });
      } catch (e) {
        if (e.status === 404 || e.status === 405) {
          // 后端尚未实现预检接口:默认走登录,登录失败再提示去注册
          this.set({ busy: false, step: 'password', mode: 'login' });
        } else {
          this.set({ busy: false, error: e.message || 'Network error — please try again' });
        }
      }
    }

    /** 第二步:密码 → 登录 或 注册 */
    async submitPassword() {
      const { email, password, password2, name, mode } = this.s;
      if (password.length < 8) return this.set({ error: 'Password must be at least 8 characters' });
      if (mode === 'register' && password !== password2) return this.set({ error: 'Passwords do not match' });
      this.set({ busy: true, error: null });
      try {
        const data = mode === 'register'
          ? await api.register(this.apiBase, email, password, name)   // BACKEND: POST /auth/register
          : await api.login(this.apiBase, email, password);           // BACKEND: POST /auth/login
        writeSession({ access_token: data.access_token, user: data.user, saved_at: Date.now() });
        this.set({ open: false, busy: false, user: data.user, password: '', password2: '' });
        if (typeof this.host.onAuthChanged === 'function') this.host.onAuthChanged(data.user);
      } catch (e) {
        let msg = e.message || 'Request failed';
        if (e.status === 401) msg = 'Incorrect email or password';
        if (e.status === 409) msg = 'This email is already registered — please log in';
        this.set({ busy: false, error: msg });
      }
    }

    async logout() {
      this.set({ menuOpen: false });
      try { await api.logout(this.apiBase); } catch (e) { }   // BACKEND: POST /auth/logout(失败静默)
      clearSession();
      this.set({ user: null });
      if (typeof this.host.onAuthChanged === 'function') this.host.onAuthChanged(null);
    }

    /** 预留:第三方登录入口(本期不开发) */
    oauth(provider) {
      this.set({ error: provider.charAt(0).toUpperCase() + provider.slice(1) + ' login is not available yet — email sign-in is supported for now.' });
    }

    /** The signed-in user is an admin (role from login / register / GET /auth/me) (#33) */
    isAdmin() { return !!(this.s.user && this.s.user.role === 'admin'); }

    displayName() {
      const u = this.s.user;
      if (!u) return 'Guest';
      return u.name || (u.email ? u.email.split('@')[0] : 'User');
    }

    /** 供模板使用的值,全部以 auth* 前缀,避免与页面自身的键冲突 */
    renderVals() {
      const s = this.s;
      const isReg = s.mode === 'register';
      const u = s.user;
      return {
        authUser: u,
        authLoggedIn: !!u,
        authLoggedOut: !u,
        authIsAdmin: this.isAdmin(),
        authInitial: u ? (this.displayName()[0] || 'U').toUpperCase() : '?',
        authDisplayName: u ? this.displayName() : 'Not signed in',
        authSubLabel: u ? (u.email || '') : 'Log in to sync your data',
        authMenuOpen: s.menuOpen,
        onAuthToggleMenu: () => this.set({ menuOpen: !s.menuOpen }),
        onAuthOpen: () => this.open(),
        onAuthClose: () => this.close(),
        onAuthLogout: () => this.logout(),

        authOpen: s.open,
        authStepEmail: s.open && s.step === 'email',
        authStepPassword: s.open && s.step === 'password',
        authIsRegister: isReg,
        authHeading: s.step === 'email' ? 'Log in or sign up' : (isReg ? 'Create your account' : 'Welcome back'),
        authSub: s.step === 'email'
          ? 'Sign in to keep your resume, chats and saved jobs across devices.'
          : (isReg ? 'New here — set a password for ' + s.email : 'Enter the password for ' + s.email),
        authEmail: s.email,
        authPassword: s.password,
        authPassword2: s.password2,
        authName: s.name,
        authPasswordType: s.showPassword ? 'text' : 'password',
        authPassword2Type: s.showPassword2 ? 'text' : 'password',
        authShowPassword: s.showPassword,
        authHidePassword: !s.showPassword,
        authShowPassword2: s.showPassword2,
        authHidePassword2: !s.showPassword2,
        onAuthToggleShowPassword: () => this.toggleShowPassword(),
        onAuthToggleShowPassword2: () => this.toggleShowPassword2(),
        onAuthEmailInput: (e) => this.set({ email: e.target.value }),
        onAuthPasswordInput: (e) => this.set({ password: e.target.value }),
        onAuthPassword2Input: (e) => this.set({ password2: e.target.value }),
        onAuthNameInput: (e) => this.set({ name: e.target.value }),
        onAuthEmailKey: (e) => { if (e.key === 'Enter') { e.preventDefault(); this.submitEmail(); } },
        onAuthPasswordKey: (e) => { if (e.key === 'Enter') { e.preventDefault(); this.submitPassword(); } },
        onAuthSubmitEmail: () => this.submitEmail(),
        onAuthSubmitPassword: () => this.submitPassword(),
        onAuthBack: () => this.back(),
        authBusy: s.busy,
        authError: s.error,
        authContinueLabel: s.busy ? 'Checking…' : 'Continue',
        authSubmitLabel: s.busy ? 'Please wait…' : (isReg ? 'Create account' : 'Log in'),
        authPasswordPlaceholder: isReg ? 'Create a password (min 8 characters)' : 'Password',
        authPrimaryStyle: {
          width: '100%', marginTop: '4px', padding: '13px 16px', borderRadius: '11px', border: 'none',
          background: 'var(--ac,#4b54d4)', color: '#fff', fontFamily: 'inherit', fontSize: '14.5px',
          fontWeight: 600, cursor: s.busy ? 'default' : 'pointer', opacity: s.busy ? 0.6 : 1,
        },
        authOauth: ['google', 'apple', 'phone'].map(p => ({
          key: p,
          label: 'Continue with ' + p.charAt(0).toUpperCase() + p.slice(1),
          onClick: () => this.oauth(p),
        })),
      };
    }
  }

  window.Auth = { STORAGE_KEY, ANON_KEY, readSession, writeSession, clearSession, headers, getAnonId, api, Controller, EMAIL_RE };
})();
