// API Service — all backend calls via jQuery $.ajax
class ApiService {
    constructor() {
        this.baseUrl = 'http://localhost:8000';
        this.currentUser = null;
    }

    _request(endpoint, options = {}) {
        return $.ajax($.extend({
            url: this.baseUrl + endpoint,
            contentType: 'application/json',
            dataType: 'json',
        }, options)).catch((xhr) => {
            const msg = xhr.responseJSON?.detail || xhr.statusText || 'Request failed';
            console.error('API error', endpoint, msg);
            throw new Error(msg);
        });
    }

    getUsers(limit = 100) {
        return this._request(`/api/users?limit=${limit}&mapped_only=true`);
    }

    getUser(userId) {
        return this._request(`/api/users/${encodeURIComponent(userId)}`);
    }

    getUserStats(userId) {
        return this._request(`/api/users/${encodeURIComponent(userId)}/stats`);
    }

    getItems(page = 1, limit = 20, domain = '', search = '') {
        const params = new URLSearchParams({ page, limit });
        if (domain) params.append('domain', domain);
        if (search) params.append('search', search);
        return this._request(`/api/items?${params}`);
    }

    getItem(itemId) {
        return this._request(`/api/items/${encodeURIComponent(itemId)}`);
    }

    getRecommendations(userId, algorithm = 'mf', limit = 20) {
        return this._request(
            `/api/recommendations/${encodeURIComponent(userId)}?algorithm=${algorithm}&limit=${limit}`
        );
    }

    rateItem(userId, itemId, rating) {
        return this._request('/api/ratings', {
            method: 'POST',
            data: JSON.stringify({ user_id: userId, item_id: itemId, rating }),
        });
    }

    getUserRatings(userId, limit = 100) {
        return this._request(
            `/api/ratings/${encodeURIComponent(userId)}?limit=${limit}`
        );
    }

    searchItems(query, domain = '', limit = 20) {
        const params = new URLSearchParams({ q: query, limit });
        if (domain) params.append('domain', domain);
        return this._request(`/api/search?${params}`);
    }

    getTrendingItems(domain = '', limit = 10) {
        const params = new URLSearchParams({ limit });
        if (domain) params.append('domain', domain);
        return this._request(`/api/trending?${params}`);
    }

    getSimilarItems(itemId, limit = 10) {
        return this._request(
            `/api/items/${encodeURIComponent(itemId)}/similar?limit=${limit}`
        );
    }

    healthCheck() {
        return this._request('/health');
    }

    setCurrentUser(userId) {
        this.currentUser = userId;
        localStorage.setItem('currentUserId', userId);
    }

    getCurrentUser() {
        if (!this.currentUser) {
            this.currentUser = localStorage.getItem('currentUserId');
        }
        return this.currentUser;
    }

    clearCurrentUser() {
        this.currentUser = null;
        localStorage.removeItem('currentUserId');
    }
}

window.apiService = new ApiService();
