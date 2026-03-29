// UI Components - Reusable UI components using jQuery and Bootstrap

class ComponentManager {
    constructor() {
        this.templates = {};
        this.initTemplates();
    }

    // Initialize templates
    initTemplates() {
        // Item card template
        this.templates.itemCard = `
            <div class="col">
                <div class="card item-card h-100" data-item-id="{{itemId}}">
                    <div class="position-relative">
                        <img src="{{imageUrl}}" class="card-img-top" alt="{{title}}">
                        <span class="badge bg-{{domainColor}} domain-badge">{{domain}}</span>
                    </div>
                    <div class="card-body d-flex flex-column">
                        <h6 class="card-title">{{title}}</h6>
                        <p class="card-text text-muted small">{{description}}</p>
                        <div class="rating-stars mb-2">
                            {{#rating}}
                                {{#stars}}<i class="bi bi-star-fill"></i>{{/stars}}
                                {{#emptyStars}}<i class="bi bi-star"></i>{{/emptyStars}}
                                <span class="ms-1">({{rating}})</span>
                            {{/rating}}
                            {{^rating}}
                                <span class="text-muted">No rating</span>
                            {{/rating}}
                        </div>
                        <div class="mt-auto">
                            <button class="btn btn-primary btn-sm w-100 view-details-btn">
                                <i class="bi bi-eye"></i> View Details
                            </button>
                        </div>
                    </div>
                </div>
            </div>
        `;

        // Recommendation row template
        this.templates.recommendationRow = `
            <div class="recommendation-row" data-algorithm="{{algorithm}}">
                <div class="row-header">
                    <div class="d-flex justify-content-between align-items-center">
                        <div>
                            <h5 class="row-title">{{title}}</h5>
                            <p class="row-subtitle">{{subtitle}}</p>
                        </div>
                        <button class="btn btn-outline-light btn-sm refresh-row-btn">
                            <i class="bi bi-arrow-clockwise"></i> Refresh
                        </button>
                    </div>
                </div>
                <div class="items-container">
                    <div class="row row-cols-2 row-cols-md-3 row-cols-lg-4 row-cols-xl-6 g-3">
                        {{#items}}
                            <div class="col">
                                <div class="card item-card h-100" data-item-id="{{itemId}}">
                                    <div class="position-relative">
                                        <img src="{{imageUrl}}" class="card-img-top" alt="{{title}}">
                                        <span class="badge bg-{{domainColor}} domain-badge">{{domain}}</span>
                                    </div>
                                    <div class="card-body p-2">
                                        <h6 class="card-title small">{{title}}</h6>
                                        <div class="rating-stars mb-1">
                                            {{#rating}}
                                                {{#stars}}<i class="bi bi-star-fill"></i>{{/stars}}
                                                {{#emptyStars}}<i class="bi bi-star"></i>{{/emptyStars}}
                                                <span class="ms-1 small">({{rating}})</span>
                                            {{/rating}}
                                        </div>
                                        <button class="btn btn-primary btn-sm w-100 view-details-btn">
                                            <i class="bi bi-eye"></i>
                                        </button>
                                    </div>
                                </div>
                            </div>
                        {{/items}}
                    </div>
                </div>
            </div>
        `;

        // User stats template
        this.templates.userStats = `
            <div class="user-stats">
                <div class="user-stat">
                    <div class="stat-value">{{totalRatings}}</div>
                    <div class="stat-label">Total Ratings</div>
                </div>
                <div class="user-stat">
                    <div class="stat-value">{{movieRatings}}</div>
                    <div class="stat-label">Movies Rated</div>
                </div>
                <div class="user-stat">
                    <div class="stat-value">{{gameRatings}}</div>
                    <div class="stat-label">Games Rated</div>
                </div>
                <div class="user-stat">
                    <div class="stat-value">{{avgRating}}</div>
                    <div class="stat-label">Avg Rating</div>
                </div>
            </div>
        `;

        // Loading spinner
        this.templates.loadingSpinner = `
            <div class="loading-spinner">
                <div class="spinner-border text-primary" role="status">
                    <span class="visually-hidden">Loading...</span>
                </div>
                <p class="mt-2">{{message}}</p>
            </div>
        `;

        // Empty state
        this.templates.emptyState = `
            <div class="empty-state">
                <i class="bi bi-{{icon}}"></i>
                <h5>{{title}}</h5>
                <p>{{message}}</p>
            </div>
        `;

        // Error message
        this.templates.errorMessage = `
            <div class="error-message">
                <i class="bi bi-exclamation-triangle"></i>
                <strong>Error:</strong> {{message}}
            </div>
        `;

        // Success message
        this.templates.successMessage = `
            <div class="success-message">
                <i class="bi bi-check-circle"></i>
                {{message}}
            </div>
        `;
    }

    // Render template with data (simple Mustache-like implementation)
    renderTemplate(template, data) {
        let html = template;
        
        // Handle simple variable replacement
        html = html.replace(/\{\{(\w+)\}\}/g, (match, key) => {
            return data[key] || '';
        });

        // Handle conditional blocks
        html = html.replace(/\{\{#(\w+)\}\}([\s\S]*?)\{\{\/\1\}\}/g, (match, key, content) => {
            return data[key] ? content : '';
        });

        // Handle inverted blocks
        html = html.replace(/\{\{^(\w+)\}\}([\s\S]*?)\{\{\/\1\}\}/g, (match, key, content) => {
            return !data[key] ? content : '';
        });

        // Handle loops
        html = html.replace(/\{\{#(\w+)\}\}([\s\S]*?)\{\{\/\1\}\}/g, (match, key, content) => {
            if (Array.isArray(data[key])) {
                return data[key].map(item => {
                    let itemHtml = content;
                    Object.keys(item).forEach(itemKey => {
                        const regex = new RegExp(`\\{\\{${itemKey}\\}\\}`, 'g');
                        itemHtml = itemHtml.replace(regex, item[itemKey] || '');
                    });
                    return itemHtml;
                }).join('');
            }
            return match;
        });

        return html;
    }

    // Show loading spinner
    showLoading(container, message = 'Loading...') {
        const spinnerHtml = this.renderTemplate(this.templates.loadingSpinner, { message });
        $(container).html(spinnerHtml);
    }

    // Show empty state
    showEmpty(container, icon, title, message) {
        const emptyHtml = this.renderTemplate(this.templates.emptyState, { icon, title, message });
        $(container).html(emptyHtml);
    }

    // Show error message
    showError(container, message) {
        const errorHtml = this.renderTemplate(this.templates.errorMessage, { message });
        $(container).html(errorHtml);
    }

    // Show success message
    showSuccess(container, message) {
        const successHtml = this.renderTemplate(this.templates.successMessage, { message });
        $(container).html(successHtml);
    }

    // Create item card
    createItemCard(item) {
        const domainColor = item.domain === 'movie' ? 'danger' : 'success';
        const stars = Math.floor(item.average_rating || 0);
        const emptyStars = 5 - stars;
        
        const data = {
            ...item,
            domainColor,
            rating: item.average_rating ? item.average_rating.toFixed(1) : null,
            stars: Array(stars).fill(null),
            emptyStars: Array(emptyStars).fill(null),
            description: item.description ? item.description.substring(0, 100) + '...' : 'No description available'
        };

        return this.renderTemplate(this.templates.itemCard, data);
    }

    // Create recommendation row
    createRecommendationRow(algorithm, title, subtitle, items) {
        const itemsHtml = items.map(item => {
            const domainColor = item.domain === 'movie' ? 'danger' : 'success';
            const stars = Math.floor(item.average_rating || 0);
            const emptyStars = 5 - stars;
            
            return {
                ...item,
                domainColor,
                rating: item.average_rating ? item.average_rating.toFixed(1) : null,
                stars: Array(stars).fill(null),
                emptyStars: Array(emptyStars).fill(null),
                title: item.title.length > 50 ? item.title.substring(0, 47) + '...' : item.title
            };
        });

        const data = {
            algorithm,
            title,
            subtitle,
            items: itemsHtml
        };

        return this.renderTemplate(this.templates.recommendationRow, data);
    }

    // Create user stats
    createUserStats(stats) {
        return this.renderTemplate(this.templates.userStats, {
            totalRatings: stats.total_ratings || 0,
            movieRatings: stats.movie_ratings || 0,
            gameRatings: stats.game_ratings || 0,
            avgRating: stats.avg_rating ? stats.avg_rating.toFixed(1) : '0.0'
        });
    }

    // Create rating stars
    createRatingStars(rating, interactive = false, itemId = null) {
        const stars = [];
        for (let i = 1; i <= 5; i++) {
            const filled = i <= rating;
            const starClass = filled ? 'bi-star-fill active' : 'bi-star';
            const interactiveClass = interactive ? 'interactive-star' : '';
            const dataAttr = itemId ? `data-item-id="${itemId}"` : '';
            
            stars.push(`<i class="bi ${starClass} star ${interactiveClass}" data-rating="${i}" ${dataAttr}></i>`);
        }
        return stars.join('');
    }

    // Initialize tooltips
    initTooltips() {
        const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
        tooltipTriggerList.map(function (tooltipTriggerEl) {
            return new bootstrap.Tooltip(tooltipTriggerEl);
        });
    }

    // Initialize popovers
    initPopovers() {
        const popoverTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="popover"]'));
        popoverTriggerList.map(function (popoverTriggerEl) {
            return new bootstrap.Popover(popoverTriggerEl);
        });
    }

    // Show toast notification
    showToast(message, type = 'info') {
        const toastHtml = `
            <div class="toast align-items-center text-white bg-${type} border-0" role="alert">
                <div class="d-flex">
                    <div class="toast-body">
                        ${message}
                    </div>
                    <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button>
                </div>
            </div>
        `;

        const toastElement = $(toastHtml);
        $('#toast-container').append(toastElement);
        
        const toast = new bootstrap.Toast(toastElement[0]);
        toast.show();

        // Remove toast element after it's hidden
        toastElement.on('hidden.bs.toast', () => {
            toastElement.remove();
        });
    }
}

// Global component manager instance
window.componentManager = new ComponentManager();
