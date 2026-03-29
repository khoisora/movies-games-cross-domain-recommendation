// Main Application Logic
class CrossRecApp {
    constructor() {
        this.currentPage = 'home';
        this.currentUser = null;
        this.recommendations = {};
        this.init();
    }

    // Initialize application
    async init() {
        console.log('Initializing CrossRec App...');
        
        // Initialize event listeners
        this.initEventListeners();
        
        // Initialize UI components
        this.initUI();
        
        // Load initial data
        await this.loadInitialData();
        
        // Show home page
        this.showPage('home');
        
        console.log('CrossRec App initialized successfully!');
    }

    // Initialize event listeners
    initEventListeners() {
        // Navigation
        $('#home-link').on('click', () => this.showPage('home'));
        $('#browse-link').on('click', () => this.showPage('browse'));
        $('#recommendations-link').on('click', () => this.showPage('recommendations'));
        
        // User selection
        $('#user-select, #user-select-home').on('change', (e) => this.onUserSelect(e.target.value));
        
        // Search
        $('#search-btn').on('click', () => this.performSearch());
        $('#search-input').on('keypress', (e) => {
            if (e.which === 13) this.performSearch();
        });
        
        // Domain filter
        $('#domain-filter').on('change', () => this.loadItems());
        
        // Refresh buttons
        $('#refresh-btn, #refresh-recs-btn').on('click', () => this.refreshRecommendations());
        $('#get-started-btn').on('click', () => this.showPage('recommendations'));
        
        // Rate items button
        $('#rate-items-btn').on('click', () => this.showPage('browse'));
        
        // Item detail modal
        $(document).on('click', '.view-details-btn', (e) => {
            const itemId = $(e.target).closest('.item-card').data('item-id');
            this.showItemDetails(itemId);
        });
        
        // Rating stars
        $(document).on('click', '.interactive-star', (e) => {
            const rating = parseInt($(e.target).data('rating'));
            const itemId = $(e.target).data('item-id');
            this.updateRatingDisplay(rating, itemId);
        });
        
        // Save rating
        $('#save-rating-btn').on('click', () => this.saveCurrentRating());
        
        // Refresh recommendation rows
        $(document).on('click', '.refresh-row-btn', (e) => {
            const algorithm = $(e.target).closest('.recommendation-row').data('algorithm');
            this.refreshRecommendationRow(algorithm);
        });
    }

    // Initialize UI components
    initUI() {
        // Initialize Select2
        $('#user-select, #user-select-home').select2({
            placeholder: 'Select a user...',
            allowClear: true,
            width: '100%'
        });
        
        // Initialize tooltips
        window.componentManager.initTooltips();
        
        // Create toast container
        if (!$('#toast-container').length) {
            $('body').append('<div id="toast-container" class="toast-container position-fixed bottom-0 end-0 p-3"></div>');
        }
    }

    // Load initial data
    async loadInitialData() {
        try {
            // Load users
            const users = await window.apiService.getUsers();
            this.populateUserSelects(users);
            
            // Check for saved user
            const savedUserId = window.apiService.getCurrentUser();
            if (savedUserId) {
                $('#user-select, #user-select-home').val(savedUserId).trigger('change');
            }
            
            // Load performance chart
            await this.loadPerformanceChart();
            
        } catch (error) {
            console.error('Failed to load initial data:', error);
            window.componentManager.showToast('Failed to load initial data', 'danger');
        }
    }

    // Populate user selects
    populateUserSelects(users) {
        const userOptions = users.map(user => ({
            id: user.external_id,
            text: `User ${user.external_id.substring(0, 8)}... (${user.total_ratings || 0} ratings)`
        }));
        
        $('#user-select, #user-select-home').empty().append(
            '<option value="">Select a user...</option>'
        );
        
        userOptions.forEach(option => {
            $('#user-select, #user-select-home').append(
                `<option value="${option.id}">${option.text}</option>`
            );
        });
        
        $('#user-select, #user-select-home').trigger('change');
    }

    // Handle user selection
    async onUserSelect(userId) {
        if (!userId) {
            this.currentUser = null;
            window.apiService.clearCurrentUser();
            this.clearUserStats();
            return;
        }
        
        try {
            this.currentUser = userId;
            window.apiService.setCurrentUser(userId);
            
            // Load user stats
            await this.loadUserStats(userId);
            
            // Load recommendations if on recommendations page
            if (this.currentPage === 'recommendations') {
                await this.loadRecommendations();
            }
            
            window.componentManager.showToast(`User ${userId.substring(0, 8)}... selected`, 'success');
            
        } catch (error) {
            console.error('Failed to select user:', error);
            window.componentManager.showToast('Failed to select user', 'danger');
        }
    }

    // Load user statistics
    async loadUserStats(userId) {
        try {
            const stats = await window.apiService.getUserStats(userId);
            const statsHtml = window.componentManager.createUserStats(stats);
            $('#user-stats').html(statsHtml);
        } catch (error) {
            console.error('Failed to load user stats:', error);
            $('#user-stats').html('<small class="text-muted">Failed to load user statistics</small>');
        }
    }

    // Clear user stats
    clearUserStats() {
        $('#user-stats').html('<small class="text-muted">Select a user to view their statistics</small>');
    }

    // Show page
    showPage(pageName) {
        // Hide all pages
        $('.page-content').addClass('d-none');
        
        // Show selected page
        $(`#${pageName}-page`).removeClass('d-none').addClass('fade-in');
        
        // Update navigation
        $('.nav-link').removeClass('active');
        $(`#${pageName}-link`).addClass('active');
        
        this.currentPage = pageName;
        
        // Load page-specific data
        this.loadPageData(pageName);
    }

    // Load page-specific data
    async loadPageData(pageName) {
        switch (pageName) {
            case 'browse':
                await this.loadItems();
                break;
            case 'recommendations':
                if (this.currentUser) {
                    await this.loadRecommendations();
                } else {
                    window.componentManager.showToast('Please select a user first', 'warning');
                    this.showPage('home');
                }
                break;
        }
    }

    // Load items for browse page
    async loadItems(page = 1) {
        const container = $('#items-grid');
        const domain = $('#domain-filter').val();
        const search = $('#search-input').val();
        
        window.componentManager.showLoading(container, 'Loading items...');
        
        try {
            const response = await window.apiService.getItems(page, 20, domain, search);
            const items = response.items || [];
            
            if (items.length === 0) {
                window.componentManager.showEmpty(container, 'search', 'No items found', 'Try adjusting your search or filters');
                return;
            }
            
            const itemsHtml = items.map(item => window.componentManager.createItemCard(item)).join('');
            container.html(itemsHtml);
            
            // Update pagination
            this.updatePagination(response.pagination);
            
        } catch (error) {
            console.error('Failed to load items:', error);
            window.componentManager.showError(container, 'Failed to load items');
        }
    }

    // Update pagination
    updatePagination(pagination) {
        const container = $('#items-pagination');
        
        if (!pagination || pagination.totalPages <= 1) {
            container.empty();
            return;
        }
        
        let paginationHtml = '';
        
        // Previous button
        if (pagination.page > 1) {
            paginationHtml += `<li class="page-item"><a class="page-link" href="#" data-page="${pagination.page - 1}">Previous</a></li>`;
        }
        
        // Page numbers
        for (let i = 1; i <= pagination.totalPages; i++) {
            const activeClass = i === pagination.page ? 'active' : '';
            paginationHtml += `<li class="page-item ${activeClass}"><a class="page-link" href="#" data-page="${i}">${i}</a></li>`;
        }
        
        // Next button
        if (pagination.page < pagination.totalPages) {
            paginationHtml += `<li class="page-item"><a class="page-link" href="#" data-page="${pagination.page + 1}">Next</a></li>`;
        }
        
        container.html(paginationHtml);
        
        // Add click handlers
        container.find('.page-link').on('click', (e) => {
            e.preventDefault();
            const page = parseInt($(e.target).data('page'));
            this.loadItems(page);
        });
    }

    // Perform search
    async performSearch() {
        await this.loadItems(1);
    }

    // Load recommendations
    async loadRecommendations() {
        if (!this.currentUser) {
            window.componentManager.showToast('Please select a user first', 'warning');
            return;
        }
        
        const container = $('#recommendation-rows');
        window.componentManager.showLoading(container, 'Loading recommendations...');
        
        try {
            // Load recommendations from different algorithms
            const algorithms = [
                { key: 'mf', title: 'Matrix Factorization', subtitle: 'Based on your rating patterns' },
                { key: 'lightgcn', title: 'LightGCN', subtitle: 'Graph-based collaborative filtering' },
                { key: 'cmf', title: 'Collective MF', subtitle: 'Cross-domain recommendations' },
                { key: 'emcdr', title: 'EMCDR', subtitle: 'Cross-domain mapping' },
                { key: 'hybrid', title: 'Hybrid', subtitle: 'Best of all algorithms' }
            ];
            
            let recommendationsHtml = '';
            
            for (const algo of algorithms) {
                try {
                    const recs = await window.apiService.getRecommendations(this.currentUser, algo.key);
                    const rowHtml = window.componentManager.createRecommendationRow(
                        algo.key,
                        algo.title,
                        algo.subtitle,
                        recs.recommendations || []
                    );
                    recommendationsHtml += rowHtml;
                } catch (error) {
                    console.error(`Failed to load ${algo.key} recommendations:`, error);
                    // Continue with other algorithms
                }
            }
            
            if (recommendationsHtml) {
                container.html(recommendationsHtml);
            } else {
                window.componentManager.showEmpty(container, 'inbox', 'No recommendations available', 'Please try selecting a different user');
            }
            
        } catch (error) {
            console.error('Failed to load recommendations:', error);
            window.componentManager.showError(container, 'Failed to load recommendations');
        }
    }

    // Refresh recommendations
    async refreshRecommendations() {
        await this.loadRecommendations();
        window.componentManager.showToast('Recommendations refreshed', 'success');
    }

    // Refresh specific recommendation row
    async refreshRecommendationRow(algorithm) {
        const row = $(`.recommendation-row[data-algorithm="${algorithm}"]`);
        const container = row.find('.items-container .row');
        
        window.componentManager.showLoading(container, 'Refreshing...');
        
        try {
            const recs = await window.apiService.getRecommendations(this.currentUser, algorithm);
            const itemsHtml = recs.recommendations.map(item => {
                const domainColor = item.domain === 'movie' ? 'danger' : 'success';
                const stars = Math.floor(item.average_rating || 0);
                const emptyStars = 5 - stars;
                
                return `
                    <div class="col">
                        <div class="card item-card h-100" data-item-id="${item.item_external_id}">
                            <div class="position-relative">
                                <img src="${item.image_url || '/placeholder.jpg'}" class="card-img-top" alt="${item.title}">
                                <span class="badge bg-${domainColor} domain-badge">${item.domain}</span>
                            </div>
                            <div class="card-body p-2">
                                <h6 class="card-title small">${item.title.length > 50 ? item.title.substring(0, 47) + '...' : item.title}</h6>
                                <div class="rating-stars mb-1">
                                    ${Array(stars).fill('<i class="bi bi-star-fill"></i>').join('')}
                                    ${Array(emptyStars).fill('<i class="bi bi-star"></i>').join('')}
                                    <span class="ms-1 small">(${item.average_rating ? item.average_rating.toFixed(1) : '0.0'})</span>
                                </div>
                                <button class="btn btn-primary btn-sm w-100 view-details-btn">
                                    <i class="bi bi-eye"></i>
                                </button>
                            </div>
                        </div>
                    </div>
                `;
            }).join('');
            
            container.html(itemsHtml);
            
        } catch (error) {
            console.error(`Failed to refresh ${algorithm} recommendations:`, error);
            window.componentManager.showError(container, 'Failed to refresh');
        }
    }

    // Show item details
    async showItemDetails(itemId) {
        const modal = $('#itemModal');
        const title = $('#itemModalTitle');
        const body = $('#itemModalBody');
        
        window.componentManager.showLoading(body, 'Loading item details...');
        
        try {
            const item = await window.apiService.getItem(itemId);
            
            title.text(item.title);
            
            const detailsHtml = `
                <div class="row">
                    <div class="col-md-4">
                        <img src="${item.image_url || '/placeholder.jpg'}" class="img-fluid rounded" alt="${item.title}">
                    </div>
                    <div class="col-md-8">
                        <p><strong>Domain:</strong> <span class="badge bg-${item.domain === 'movie' ? 'danger' : 'success'}">${item.domain}</span></p>
                        <p><strong>Category:</strong> ${item.main_category || 'N/A'}</p>
                        <p><strong>Price:</strong> $${item.price || 'N/A'}</p>
                        <p><strong>Average Rating:</strong> ${item.average_rating ? item.average_rating.toFixed(1) : 'N/A'}</p>
                        <p><strong>Description:</strong></p>
                        <p>${item.description || 'No description available'}</p>
                    </div>
                </div>
            `;
            
            body.html(detailsHtml);
            
            // Load user's rating for this item
            if (this.currentUser) {
                await this.loadUserRating(itemId);
            } else {
                $('#item-rating').html('<p class="text-muted">Please select a user to rate this item</p>');
                $('#save-rating-btn').hide();
            }
            
            // Show modal
            modal.modal('show');
            
        } catch (error) {
            console.error('Failed to load item details:', error);
            window.componentManager.showError(body, 'Failed to load item details');
        }
    }

    // Load user rating for an item
    async loadUserRating(itemId) {
        try {
            const ratings = await window.apiService.getUserRatings(this.currentUser);
            const userRating = ratings.find(r => r.item_external_id === itemId);
            const rating = userRating ? userRating.rating : 0;
            
            const ratingHtml = window.componentManager.createRatingStars(rating, true, itemId);
            $('#item-rating').html(ratingHtml);
            $('#save-rating-btn').show();
            
        } catch (error) {
            console.error('Failed to load user rating:', error);
            $('#item-rating').html('<p class="text-muted">Failed to load rating</p>');
            $('#save-rating-btn').hide();
        }
    }

    // Update rating display
    updateRatingDisplay(rating, itemId) {
        const ratingHtml = window.componentManager.createRatingStars(rating, true, itemId);
        $('#item-rating').html(ratingHtml);
    }

    // Save current rating
    async saveCurrentRating() {
        const activeStar = $('#item-rating .star.active');
        const itemId = activeStar.data('item-id');
        const rating = activeStar.length ? parseInt(activeStar.data('rating')) : 0;
        
        if (!this.currentUser || !itemId || rating === 0) {
            window.componentManager.showToast('Please select a rating', 'warning');
            return;
        }
        
        try {
            await window.apiService.rateItem(this.currentUser, itemId, rating);
            window.componentManager.showToast('Rating saved successfully!', 'success');
            
            // Close modal
            $('#itemModal').modal('hide');
            
            // Refresh recommendations
            if (this.currentPage === 'recommendations') {
                await this.loadRecommendations();
            }
            
        } catch (error) {
            console.error('Failed to save rating:', error);
            window.componentManager.showToast('Failed to save rating', 'danger');
        }
    }

    // Load performance chart
    async loadPerformanceChart() {
        const canvas = $('#performance-chart');
        if (!canvas.length) return;
        
        try {
            // This would typically come from an API endpoint
            // For now, using mock data
            const data = {
                labels: ['MF', 'NCF', 'LightGCN', 'CMF', 'EMCDR', 'Bi-TGCF'],
                datasets: [
                    {
                        label: 'NDCG@10',
                        data: [0.0028, 0.0001, 0.0060, 0.0004, 0.0000, null],
                        backgroundColor: 'rgba(13, 110, 253, 0.5)',
                        borderColor: 'rgba(13, 110, 253, 1)',
                        borderWidth: 1
                    },
                    {
                        label: 'Recall@10',
                        data: [0.0060, 0.0005, 0.0120, 0.0010, 0.0000, null],
                        backgroundColor: 'rgba(25, 135, 84, 0.5)',
                        borderColor: 'rgba(25, 135, 84, 1)',
                        borderWidth: 1
                    }
                ]
            };
            
            const config = {
                type: 'bar',
                data: data,
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        title: {
                            display: true,
                            text: 'Algorithm Performance Comparison'
                        },
                        legend: {
                            display: true
                        }
                    },
                    scales: {
                        y: {
                            beginAtZero: true,
                            title: {
                                display: true,
                                text: 'Score'
                            }
                        },
                        x: {
                            title: {
                                display: true,
                                text: 'Algorithm'
                            }
                        }
                    }
                }
            };
            
            new Chart(canvas[0], config);
            
        } catch (error) {
            console.error('Failed to load performance chart:', error);
        }
    }
}

// Initialize app when DOM is ready
$(document).ready(() => {
    window.app = new CrossRecApp();
});
