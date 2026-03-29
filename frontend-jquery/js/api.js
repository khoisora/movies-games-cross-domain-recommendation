// API Service - Handles all communication with the backend
class ApiService {
    constructor() {
        this.baseUrl = 'http://localhost:8000';
        this.currentUser = null;
    }

    // Generic request method
    async request(endpoint, options = {}) {
        const url = `${this.baseUrl}${endpoint}`;
        const defaultOptions = {
            headers: {
                'Content-Type': 'application/json',
            },
        };
        
        const finalOptions = { ...defaultOptions, ...options };
        
        try {
            const response = await fetch(url, finalOptions);
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            return await response.json();
        } catch (error) {
            console.error('API request failed:', error);
            throw error;
        }
    }

    // Get all users
    async getUsers() {
        return this.request('/api/users');
    }

    // Get user details
    async getUser(userId) {
        return this.request(`/api/users/${userId}`);
    }

    // Get items
    async getItems(page = 1, limit = 20, domain = '', search = '') {
        const params = new URLSearchParams({
            page: page.toString(),
            limit: limit.toString(),
        });
        
        if (domain) params.append('domain', domain);
        if (search) params.append('search', search);
        
        return this.request(`/api/items?${params.toString()}`);
    }

    // Get item details
    async getItem(itemId) {
        return this.request(`/api/items/${itemId}`);
    }

    // Get recommendations for a user
    async getRecommendations(userId, algorithm = 'hybrid') {
        return this.request(`/api/recommendations/${userId}?algorithm=${algorithm}`);
    }

    // Rate an item
    async rateItem(userId, itemId, rating) {
        return this.request(`/api/ratings`, {
            method: 'POST',
            body: JSON.stringify({
                user_external_id: userId,
                item_external_id: itemId,
                rating: rating
            })
        });
    }

    // Get user ratings
    async getUserRatings(userId) {
        return this.request(`/api/ratings/${userId}`);
    }

    // Get user statistics
    async getUserStats(userId) {
        return this.request(`/api/users/${userId}/stats`);
    }

    // Search items
    async searchItems(query, domain = '') {
        const params = new URLSearchParams({
            q: query,
        });
        
        if (domain) params.append('domain', domain);
        
        return this.request(`/api/search?${params.toString()}`);
    }

    // Get trending items
    async getTrendingItems(domain = '', limit = 10) {
        const params = new URLSearchParams({
            limit: limit.toString(),
        });
        
        if (domain) params.append('domain', domain);
        
        return this.request(`/api/trending?${params.toString()}`);
    }

    // Get similar items
    async getSimilarItems(itemId, limit = 10) {
        return this.request(`/api/items/${itemId}/similar?limit=${limit}`);
    }

    // Get explanation for recommendation
    async getExplanation(userId, itemId) {
        return this.request(`/api/explanations/${userId}/${itemId}`);
    }

    // Health check
    async healthCheck() {
        return this.request('/health');
    }

    // Set current user
    setCurrentUser(userId) {
        this.currentUser = userId;
        localStorage.setItem('currentUserId', userId);
    }

    // Get current user
    getCurrentUser() {
        if (!this.currentUser) {
            this.currentUser = localStorage.getItem('currentUserId');
        }
        return this.currentUser;
    }

    // Clear current user
    clearCurrentUser() {
        this.currentUser = null;
        localStorage.removeItem('currentUserId');
    }
}

// Global API instance
window.apiService = new ApiService();
