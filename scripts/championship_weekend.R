# Current selection forecast: fixed regular season, confirmed title fixtures only.
# No regular-season, finalist-selection, or CFP game outcomes are resimulated.
weekend_pod_order <- function(score, h2h, bonus) {
  remaining <- seq_along(score); carry <- integer(); placed <- integer()
  while (length(remaining)) {
    available <- setdiff(remaining, carry)
    available <- available[order(score[available], names(score)[available])]
    pool <- c(carry, head(available, max(0L, 6L - length(carry))))
    adjusted <- score[pool] - bonus * rowSums(h2h[pool, pool, drop = FALSE])
    ordered <- pool[order(adjusted, score[pool], names(score)[pool])]
    take <- min(if (length(placed) < 16L) 4L else 3L, length(ordered))
    placed <- c(placed, head(ordered, take)); carry <- tail(ordered, -take)
    remaining <- setdiff(remaining, head(ordered, take))
  }
  names(score)[placed]
}

weekend_draws <- function(regular, teams, poll, fitted, fixtures, spec, results, simulations) {
  stopifnot(simulations > 0L, !anyNA(regular$result), all(regular$result != 0),
            !anyDuplicated(c(fixtures$home_team, fixtures$away_team)))
  names_all <- teams$team; n <- length(names_all)
  fbs_names <- teams$team[teams$postseason_eligible %in% TRUE]
  ix <- match(fbs_names, names_all); nf <- length(ix)
  conf <- setNames(teams$conference, names_all)
  if (!all(c(fixtures$home_team, fixtures$away_team) %in% names_all)) stop('Unknown championship participant')
  for (c in P4_CONFS) if (sum(fixtures$conference == c) != 1L) stop('Missing confirmed P4 fixture: ', c)
  regular$sim <- 1L
  base_st <- data.frame(sim=1L, team=fbs_names)
  advanced <- committee_timeline_scores(base_st, regular, poll, fitted, fbs_names, conf)
  initial_rank <- setNames(rep(30, n), names_all)
  initial_rank[fbs_names] <- pmin(30, 31 - advanced$score)
  A <- W <- matrix(0, n, n, dimnames=list(names_all,names_all))
  for (i in seq_len(nrow(regular))) {
    h <- regular$home_team[i]; a <- regular$away_team[i]
    A[h,a] <- A[h,a]+1; A[a,h] <- A[a,h]+1
    if (regular$result[i] > 0) W[h,a] <- W[h,a]+1 else W[a,h] <- W[a,h]+1
  }
  reg_n <- rowSums(A); reg_w <- rowSums(W); reg_l <- reg_n-reg_w
  ng <- nrow(fixtures)
  games <- fixtures[rep(seq_len(ng), times=simulations),,drop=FALSE]
  games$sim <- rep(seq_len(simulations), each=ng)
  games$game_type <- 'CONF_CHAMP'; games$week <- max(regular$week)+1L
  if (!'result' %in% names(games)) games$result <- NA_real_
  games$home_points <- games$away_points <- NA_real_
  games <- results(teams, games, games$week[1], spec)$games
  stopifnot(!anyNA(games$result), all(games$result != 0))
  margins <- matrix(games$result, nrow=ng, ncol=simulations)
  title_w <- title_margin <- matrix(0, n, simulations)
  title_n <- numeric(n); opp <- seq_len(n)
  for (j in seq_len(ng)) {
    h <- match(fixtures$home_team[j],names_all); a <- match(fixtures$away_team[j],names_all)
    title_n[c(h,a)] <- 1; opp[h] <- a; opp[a] <- h
    title_w[h,] <- as.integer(margins[j,]>0); title_w[a,] <- as.integer(margins[j,]<0)
    title_margin[h,] <- pmax(-35,pmin(35,margins[j,]))/7
    title_margin[a,] <- -title_margin[h,]
  }
  wins <- reg_w + title_w; total <- pmax(1,reg_n+title_n)
  pct <- wins/total
  opct <- pct[opp,,drop=FALSE]*title_n
  qw <- W %*% pct + title_w*opct
  bl <- reg_l - (A-W) %*% pct + (title_n-title_w)*(1-opct)
  sos <- (A %*% pct + opct)/total
  weights <- unlist(fitted$weights)
  wt <- function(name) if (name %in% names(weights)) weights[[name]] else 0
  fixed <- fitted$intercept + wt('prior_rank')*initial_rank + wt('prior_sq')*initial_rank^2/30 +
    wt('power')*as.integer(conf %in% P4_CONFS | names_all=='Notre Dame') + wt('games')*(reg_n+title_n)
  score <- matrix(fixed,n,simulations) + wt('win_pct')*pct + wt('sos')*sos +
    wt('quality_wins')*qw + wt('bad_losses')*bl + wt('title_win')*title_w +
    wt('title_loss')*(title_n-title_w) + wt('title_margin')*title_margin +
    wt('title_win_opponent')*title_w*(30-initial_rank[opp])/10 +
    wt('title_loss_opponent')*(title_n-title_w)*(30-initial_rank[opp])/10
  seed <- rank <- matrix(NA_integer_,nf,simulations,dimnames=list(fbs_names,NULL))
  g6_auto <- matrix(FALSE,nf,simulations)
  h2h_base <- (W>0)[ix,ix,drop=FALSE]
  p4_games <- which(fixtures$conference %in% P4_CONFS)
  for (id in seq_len(simulations)) {
    h2h <- h2h_base
    for (j in seq_len(ng)) {
      h <- fixtures$home_team[j]; a <- fixtures$away_team[j]
      if (h %in% fbs_names && a %in% fbs_names) h2h[if(margins[j,id]>0) h else a,if(margins[j,id]>0) a else h] <- TRUE
    }
    predicted <- setNames(score[ix,id],fbs_names)
    order <- weekend_pod_order(predicted,h2h,as.numeric(fitted$pod_head_to_head_bonus))
    rank[match(order,fbs_names),id] <- seq_len(nf)
    champions <- vapply(p4_games,function(j) if(margins[j,id]>0) fixtures$home_team[j] else fixtures$away_team[j],character(1))
    g6 <- order[conf[order] %in% G6_CONFS][1]
    g6_auto[match(g6,fbs_names),id] <- TRUE
    selected <- unique(c(champions,g6,if('Notre Dame' %in% head(order,12)) 'Notre Dame'))
    selected <- c(selected,head(setdiff(order,selected),12L-length(selected)))
    field <- order[order %in% selected]
    seed[match(field,fbs_names),id] <- seq_len(12)
    if (id %% 2500L == 0L) message('Championship-only selection: ',id,'/',simulations)
  }
  list(rank=rank,seed=seed,g6=g6_auto,wins=wins[ix,,drop=FALSE],
       losses=(reg_n+title_n-wins)[ix,,drop=FALSE],champions=title_w[ix,,drop=FALSE],
       regular_wins=reg_w[ix],regular_losses=reg_l[ix],fixtures=fixtures)
}

export_championship_weekend <- function(input, simulations) {
  path <- file.path(viz,'championship_weekend.json')
  config <- jsonlite::fromJSON(path,simplifyDataFrame=TRUE)
  fixtures <- config$games
  regular <- input$games[input$games$game_type=='REG' & !is.na(input$games$result),,drop=FALSE]
  omitted <- input$games[input$games$game_type=='REG' & is.na(input$games$result),,drop=FALSE]
  poll <- read_json(file.path(viz,'cfp_rankings.json'))
  fitted <- read_json(file.path(viz,'committee_timeline_model.json'))
  if('--point-only' %in% args) {
    path <- file.path(viz,'playoff_current.json')
    out <- read_json(path)
    out$bracket <- weekend_point_projection(regular,input$teams,poll,fitted,fixtures,input$spec,model,out$teams)
    write_json(out,path,auto_unbox=TRUE,pretty=TRUE,digits=8,null='null')
    message('Refreshed predicted-scoreline bracket; probability draws preserved')
    return(invisible(NULL))
  }
  set.seed(20261204L)
  d <- weekend_draws(regular,input$teams,poll,fitted,fixtures,input$spec,model_results,simulations)
  names_draw <- rownames(d$seed)
  rows <- lapply(seq_along(names_draw),function(i) {
    team <- names_draw[i]; seeds <- d$seed[i,]; ranks <- d$rank[i,]
    list(team=team,conference=team_meta[[team]]$conference,
      power_rank=unname(input$rankings$rank[match(team,input$rankings$team)]),
      rating=unname(input$analytics$rating[match(team,input$analytics$team)]),
      avg_wins=mean(d$wins[i,]),avg_losses=mean(d$losses[i,]),
      conf_champ=mean(d$champions[i,]),playoff=mean(!is.na(seeds)),bye=mean(!is.na(seeds)&seeds<=4),
      qf=NULL,sf=NULL,final=NULL,champ=NULL,
      seeds=as.list(vapply(1:12,function(s) mean(!is.na(seeds)&seeds==s),numeric(1))),
      seed_outlooks=lapply(1:12,function(s) {
        at <- !is.na(seeds)&seeds==s
        if(!any(at)) return(NULL)
        list(samples=sum(at),score=mean(31-ranks[at]),wins=mean(d$wins[i,at]),losses=mean(d$losses[i,at]),conf_champ=mean(d$champions[i,at]))
      }),predicted_resume_score=mean(31-ranks),projected_rank=mean(ranks),
      current_cfp_rank={r<-Filter(function(r) r$team==team,poll$rankings);if(length(r)) r[[1]]$rank else NULL},
      g6_bid=mean(d$g6[i,]),wins_in=if(any(!is.na(seeds))) mean(d$wins[i,!is.na(seeds)]) else NULL,
      wins_out=if(any(is.na(seeds))) mean(d$wins[i,is.na(seeds)]) else NULL)
  })
  template_path <- file.path(viz,'playoff_current.json')
  out <- read_json(template_path)
  out$n_sims <- simulations; out$teams <- rows; out$version <- 'current'; out$locked <- FALSE
  out$simulation_scope <- 'championship-weekend-only'; out$postseason_simulated <- FALSE
  out$generated_at <- format(Sys.time(),'%Y-%m-%dT%H:%M:%SZ',tz='UTC')
  out$engine <- 'Fixed regular-season results + confirmed championship fixtures + weekly committee model'
  out$basis <- paste0(format(simulations,big.mark=','),' championship-weekend simulations; regular-season results fixed; championship participants locked; no regular-season or CFP game draws')
  if(nrow(omitted)) out$basis <- paste0(out$basis, '; ',nrow(omitted),' unavailable regular-season finals excluded, never simulated')
  out$committee_anchor <- list(released=poll$released,games_through=poll$games_through,source_url=poll$source_url,method='Weekly as-of CFP transitions; regular season fixed')
  out$committee_model_revision <- fitted$model_revision
  out$championship_games <- lapply(seq_len(nrow(fixtures)),function(i) as.list(fixtures[i,]))
  out$unresolved_championships <- config$unresolved
  out$unavailable_regular_finals <- lapply(seq_len(nrow(omitted)),function(i) list(home=omitted$home_team[i],away=omitted$away_team[i]))
  out$regular_season_games_simulated <- 0L
  out$conference_method <- 'Confirmed championship participants are fixed in every draw; winners and margins alone vary. Unconfirmed fixtures are listed separately, never invented.'
  out$bracket <- weekend_point_projection(regular,input$teams,poll,fitted,fixtures,input$spec,model,rows)
  out$game_impacts <- NULL
  max_wins <- max(d$wins)
  out$win_dist <- setNames(lapply(seq_along(names_draw),function(i) as.list(tabulate(d$wins[i,]+1L,nbins=max_wins+1L))),names_draw)
  cp <- list(id='final',label='End of regular season',week=max(regular$week))
  out$record_odds <- list(generated_at=out$generated_at,min_samples=30L,checkpoints=list(cp),teams=setNames(lapply(seq_along(names_draw),function(i) {
    list(current_wins=unname(d$regular_wins[i]),current_losses=unname(d$regular_losses[i]),remaining=0L,
      checkpoints=list(final=list(list(wins=unname(d$regular_wins[i]),losses=unname(d$regular_losses[i]),samples=simulations,made=sum(!is.na(d$seed[i,])),playoff=mean(!is.na(d$seed[i,])),record_probability=1))))
  }),names_draw))
  write_json(out,template_path,auto_unbox=TRUE,pretty=TRUE,digits=8,null='null')
  message('Wrote championship-only projection: ',simulations,' draws; ',nrow(fixtures),' confirmed fixtures')
}

# Same probability, probit margin, points model and rounding as app.js predict/displayScore.
weekend_scorelines <- function(fixtures, spec, football_model) {
  side <- function(scorer, opponent, home) {
    S <- unlist(football_model$teams[[scorer]], use.names=FALSE)
    O <- unlist(football_model$teams[[opponent]], use.names=FALSE)
    P <- football_model$points_v2
    if(is.null(P) || is.null(P$team_inputs)) {
      P <- football_model$points
      return(P$intercept + sum(unlist(P$coef)*c(S[1],O[2],home)))
    }
    fallback <- c(28,28,P$league_pace,P$league_pace)
    si <- unlist(P$team_inputs[[scorer]]); if(!length(si)) si <- fallback
    oi <- unlist(P$team_inputs[[opponent]]); if(!length(oi)) oi <- fallback
    x <- c(S[1],O[2],home,si[1],oi[2],si[3],oi[4],
           si[1]*si[3]/P$league_pace,oi[2]*oi[4]/P$league_pace)
    P$intercept + sum(unlist(P$coef)*x)
  }
  out <- fixtures
  out$home_win_probability <- probability(fixtures$home_team,fixtures$away_team,fixtures$neutral==1,spec)
  sigma <- spec$sigma %||% football_model$margin$sigma
  margin <- qnorm(pmax(.001,pmin(.999,out$home_win_probability)))*sigma
  for(i in seq_len(nrow(out))) {
    h <- out$home_team[i]; a <- out$away_team[i]
    total <- side(h,a,as.integer(out$neutral[i]!=1)) + side(a,h,0)
    hp <- max(0,floor((total+margin[i])/2+.5)); ap <- max(0,floor((total-margin[i])/2+.5))
    if(hp==ap) {if(margin[i]>=0) hp<-hp+1 else ap<-ap+1}
    # A recorded championship final overrides the prediction.
    if(!is.na(out$result[i])) {hp<-max(out$result[i],0);ap<-max(-out$result[i],0)}
    out$home_points[i] <- hp; out$away_points[i] <- ap
    out$result[i] <- hp-ap
  }
  out
}

weekend_point_projection <- function(regular,teams,poll,fitted,fixtures,spec,football_model,probability_rows) {
  scores <- weekend_scorelines(fixtures,spec,football_model)
  exact <- function(teams,games,week,spec) {
    stopifnot(nrow(games)==nrow(scores))
    games$result <- scores$result
    list(games=games)
  }
  point <- weekend_draws(regular,teams,poll,fitted,scores,spec,exact,1L)
  names_draw <- rownames(point$rank)
  rows <- lapply(probability_rows,function(row) {
    i <- match(row$team,names_draw)
    row$predicted_resume_score <- 31-point$rank[i,1]
    row$projected_rank <- point$rank[i,1]
    row$conf_champ <- point$champions[i,1]
    row
  })
  bracket <- build_bracket(rows)
  bracket$selection_method <- 'Model-predicted championship scorelines; one coherent committee ranking and selection'
  bracket$projection_type <- 'predicted-scorelines'
  bracket$championship_scores <- lapply(seq_len(nrow(scores)),function(i) as.list(scores[i,]))
  order <- order(point$rank[,1])
  bracket$committee_rankings <- lapply(order,function(i) list(team=names_draw[i],rank=point$rank[i,1],
    wins=point$wins[i,1],losses=point$losses[i,1]))
  bracket
}
