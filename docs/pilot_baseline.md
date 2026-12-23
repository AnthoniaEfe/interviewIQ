# Phase 1.2 baseline calibration pilot

Serves: RO3 | Phase 1.2.

This report calibrates the baseline generator on dev pairs only. The classifier and judge prompts are draft `pilot` prompts.

- Recommended reasoning_effort: `none`
- Shared generation temperature: `1.0`. gpt-6-luna rejected `temperature=0.7` at `reasoning_effort=low`. Both arms use `temperature=1.0`.
- The earlier attempt `20261224-001932-p1-pilot-compare-none-live` used `temperature=0.7` and is excluded. `20261224-001945-p1-pilot-compare-low-live` failed on that temperature.
- Pilot runs: 20261224-002113-p1-pilot-t1-compare-none-live, 20261224-002127-p1-pilot-t1-compare-low-live, 20261224-002140-p1-pilot-t1-confirm-none-live
- Evaluation run: `20261224-002152-p1-pilot-t1-eval-live`

## Generation

| effort | arm | sets | parse success | finish reasons | output mean | output p95 | output max | reasoning mean | reasoning p95 | reasoning max | mean words/question | cost per pair | latency mean s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| low | baseline_instructed | 5 | 5/5 | stop=5 | 387.2000 | 430.0000 | 437.0000 | 67.4000 | 86.2000 | 87.0000 | 24.8800 | 0.0003 | 4.8538 |
| low | baseline_naive | 5 | 5/5 | stop=5 | 323.2000 | 370.2000 | 375.0000 | 42.2000 | 66.6000 | 68.0000 | 20.9800 | 0.0002 | 4.0025 |
| none | baseline_instructed | 10 | 10/10 | stop=10 | 329.4000 | 375.8500 | 379.0000 | 0.0000 | 0.0000 | 0.0000 | 25.8300 | 0.0002 | 4.5128 |
| none | baseline_naive | 10 | 10/10 | stop=10 | 263.3000 | 310.3000 | 322.0000 | 0.0000 | 0.0000 | 0.0000 | 20.1900 | 0.0002 | 4.1019 |

Recommended generation `max_tokens` = ceil(1.5 × p95 output tokens) = `559`.

The choice of reasoning effort uses the predeclared rule in `configs/pilot_baseline.yaml`: higher parse success, then fewer `finish_reason=length` results, then lower cost per pair. A remaining tie chooses `none`.

## Classifier and judge

### classifier

- calls: 60
- parse success: 60/60
- finish_reason counts: {'stop': 60}
- reasoning_tokens mean / p95 / max: 45.4333 / 153.1000 / 192.0000
- reasoning_tokens is 0: False
- minimum reasoning_tokens: 1.0000
- temperature 0 accepted: accepted
- recommended `classifier.max_tokens`: 810

### judge

- calls: 30
- parse success: 30/30
- finish_reason counts: {'stop': 30}
- reasoning_tokens mean / p95 / max: 16.0667 / 58.3000 / 90.0000
- reasoning_tokens is 0: False
- minimum reasoning_tokens: 1.0000
- temperature 0 accepted: accepted
- recommended `judge.max_tokens`: 782

GLM-5.3-Flash thinking cannot be disabled. The lowest configured reasoning effort is `low`. Reasoning tokens were not 0; the minimum observed reasoning-token count was 1. Temperature 0 was accepted by both the classifier and the judge.

## Projected cost

- baseline_naive observed generation cost per pair: $0.000198
- baseline_instructed observed generation cost per pair: $0.000237
- Projected generation cost for 200 test pairs × 2 arms: $0.087142
- Projected generation cost for 20 × 3 repeats × 2 arms: $0.026143

## Example question sets

### cv_009150f0d6c7db6b__jd_722d66ab16620385 (baseline_instructed)

Anonymised JD excerpt: Java dev -2+ year experience with Java - on-hand expirience with JavaEE, JDK8 (Multithreading (ServiceExecutors, CompletableFuture), Stream API, Collections, I/O Streams) - expirience with devoloping apps in either Spring (prefersbly SpringBoot) or JEE (WildFly, WildFly Swarm) in…

Anonymised CV excerpt: My number one goal is to become a professional business analyst. I am particularly interested in this job, as I have finished Business Analyst courses recently. This is my great desire to become a professional Business Analyst. Among my strengths are good negotiation skills, logi…

- This role is a Java developer position, while your CV says coding is not for you and identifies business analysis as your goal. What has changed, and why are you pursuing this role?
- You list no Java development experience. What Java, JavaEE, or Spring work have you done, and how would you demonstrate your readiness for the role?
- How would you explain dependency injection to a teammate, and what benefits does it offer in a Spring or JavaEE application?
- Suppose a REST endpoint must process many independent records concurrently. How might you use Java 8 executors or CompletableFuture, and what risks would you consider?
- Describe how you would test a REST API with Postman and automate its checks with JUnit or another testing framework.
- Tell me about a time in your assistant or business-owner work when you translated an unclear request into precise requirements. What was the outcome?
- A developer says a requested feature is technically expensive, while the business owner insists it is urgent. How would you help clarify priorities and reach a decision?
- Your CV highlights negotiation and fast decision-making. Tell me about a disagreement you handled, and how you ensured the decision was based on sound information.
- This position involves hands-on coding and technical learning, rather than primarily business analysis. Which parts genuinely motivate you, and how does the role fit your longer-term plans?
- How comfortable are you discussing technical issues and documenting decisions in English? Please describe a situation where you used English professionally.

### cv_009150f0d6c7db6b__jd_722d66ab16620385 (baseline_naive)

Anonymised JD excerpt: Java dev -2+ year experience with Java - on-hand expirience with JavaEE, JDK8 (Multithreading (ServiceExecutors, CompletableFuture), Stream API, Collections, I/O Streams) - expirience with devoloping apps in either Spring (prefersbly SpringBoot) or JEE (WildFly, WildFly Swarm) in…

Anonymised CV excerpt: My number one goal is to become a professional business analyst. I am particularly interested in this job, as I have finished Business Analyst courses recently. This is my great desire to become a professional Business Analyst. Among my strengths are good negotiation skills, logi…

- Your CV says coding is not your strength and your goal is to become a business analyst. What interests you about this Java developer role?
- What hands-on experience, if any, do you have with Java, and what have you built with it?
- How familiar are you with Java 8 features such as Streams, Collections, and I/O Streams? Please share an example.
- Have you used Java multithreading, Executors, or CompletableFuture? If so, describe a task you implemented.
- What experience do you have developing applications with Spring Boot, Spring, or Java EE?
- How would you explain dependency injection and its benefits in a Java application?
- What REST APIs have you implemented or tested, and how have you used Postman?
- Which Java testing frameworks have you used, and how did you apply them to test your code?
- Can you describe a technical challenge you solved under a tight deadline, including your specific contribution?
- How would you assess your spoken and written English, and can you describe a time you used English in a professional setting?

### cv_491aab2db501c1f9__jd_5806d84ed4dd198f (baseline_instructed)

Anonymised JD excerpt: Data Engineer Data Engineer Responsibilities include, but are not limited to the following, on an as-needed basis: ● Work with data analysts, game producers, and customer service to help define technology needs for the logging, processing, storage and presentation of data in a ma…

Anonymised CV excerpt: 1. Independently solve tasks on feature level in distributed systems with: - migrations when needed - zero downtime in a system - no deployment order strategy 2. Contributed in development and refactoring of scalable and performant platform serving thousands of transaction per da…

- You describe supporting a platform handling 400–500 events per second. How did you design its event ingestion and processing, and what bottlenecks or reliability trade-offs did you address?
- Tell me about a production data-quality or processing issue you investigated. How did you identify the root cause, coordinate with others, and prevent recurrence?
- Your experience highlights Scala, Kafka, and distributed systems, while this role requires strong Python and SQL. What data pipelines have you built with Python and SQL, and where would you need to develop further?
- How have you used Spark or another distributed processing framework, and how would you approach a batch transformation that must handle growing event volumes?
- This team uses Airflow to orchestrate data workflows. What orchestration tools or scheduling patterns have you worked with, and how would you manage retries, dependencies, and backfills in Airflow?
- Describe how you would combine game events, marketing campaign data, and third-party API data into a reliable report for a User Acquisition team. What validation and freshness checks would you include?
- You have used Redshift and AWS. What datasets or workloads did you support there, and how would you investigate a slow or costly analytical query?
- Tell me about a time you translated an ambiguous request from a non-engineering stakeholder into a data tool or report. How did you confirm it delivered business value?
- You prefer building backend systems and would rather avoid frontend tasks. How comfortable are you owning reports or dashboards with tools such as Looker or Tableau, and how would you handle that responsibility?
- You value trust, individual responsibility, and kind teammates, and note a restriction regarding Russian or Belarusian customers or colleagues. What conditions help you collaborate effectively, and are there any constraints we should clarify for this role?

### cv_491aab2db501c1f9__jd_5806d84ed4dd198f (baseline_naive)

Anonymised JD excerpt: Data Engineer Data Engineer Responsibilities include, but are not limited to the following, on an as-needed basis: ● Work with data analysts, game producers, and customer service to help define technology needs for the logging, processing, storage and presentation of data in a ma…

Anonymised CV excerpt: 1. Independently solve tasks on feature level in distributed systems with: - migrations when needed - zero downtime in a system - no deployment order strategy 2. Contributed in development and refactoring of scalable and performant platform serving thousands of transaction per da…

- Describe a data pipeline you designed or maintained, from source ingestion through processing and storage. What were the key trade-offs?
- Your CV highlights Scala, Kafka, and distributed systems. How would you apply that experience to build reliable analytics pipelines for game events?
- How strong is your hands-on Python and SQL experience? Could you describe a project where you used each to solve a data problem?
- How would you design an ETL workflow that integrates event streams, third-party APIs, and relational data while handling duplicates and late-arriving records?
- What experience do you have with Apache Airflow or comparable orchestration tools? How have you handled retries, dependencies, and backfills?
- Tell me about a production data-quality issue you encountered. How did you detect, investigate, resolve, and prevent it?
- You have worked with Redshift and AWS. How have you used them, and what would you consider when optimizing analytics workloads and costs?
- Describe a time you worked with non-engineering stakeholders to clarify analytical needs and deliver a report or data tool. How did you measure its usefulness?
- Have you worked with user acquisition, marketing, LiveOps, or game analytics? If not, how would you approach learning the relevant metrics and event model?
- Your CV mentions service monitoring with Prometheus and Grafana. What data-pipeline health metrics and dashboards would you build for analysts and business teams?

### cv_723fcd4c748afd50__jd_20892dac0fec2063 (baseline_instructed)

Anonymised JD excerpt: International IT-company is looking for PHP developer (Backend) International IT-company is looking for PHP developer (Backend) Warsaw, Poland Strong knowledge of PHP 2 - 3 years of experience in back-end focused web development Experience with Mysql Experience with Zend framewor…

Anonymised CV excerpt: I am proud of the project, I wrote both the front part and the back part, completely from scratch, uploaded to the server, connected the queue, set up the publication of news in time and also made a dynamic sitemap that automatically updated indexes and SEO optimization, configur…

- You describe building a site from scratch across frontend and backend. How did you structure its PHP application, and what trade-offs informed that architecture?
- This role uses Zend. Which Zend versions or components have you worked with, and how would you adapt if your experience is primarily with another PHP framework?
- Tell me about a REST API you designed or maintained: how did you handle validation, authentication, errors, and versioning?
- What database schema and indexing decisions have you made in MySQL, and how did you diagnose or improve a slow query?
- You mention queues and scheduled news publication. How did you implement job processing, retries, and failure monitoring?
- Describe a payment or cryptocurrency integration that was difficult to make reliable. How did you handle duplicate callbacks, transaction state, and security?
- Your CV mentions configuring servers and SSL. What production issue have you diagnosed yourself, and how did you prevent it from recurring?
- The position expects familiarity with HTML/CSS, jQuery, JavaScript, and AngularJS. Which have you used, and how did your frontend work interact with backend APIs?
- Your profile says over six years and “Senior Backend developer,” while this role asks for two to three years’ experience. What are you looking for in this position, and how would its scope fit your goals?
- Tell me about a disagreement or changing requirement on a project. How did you communicate with teammates or stakeholders and still deliver a maintainable result?

## Prompt notes

No prompt change is recommended from this calibration. Any format fix will be listed here for approval.
